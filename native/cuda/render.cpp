// MP4 -> mapped NVDEC surface -> fused CUDA compositor -> NVENC surface -> MP4.
#include <cuda.h>
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext_cuda.h>
#include <libavutil/opt.h>
}
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef EMBED_CUDA_KERNEL
#include "kernels.h"
#endif

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
static void check(int rc, const char* op) {
    if (rc >= 0) return;
    char msg[AV_ERROR_MAX_STRING_SIZE]{};
    av_strerror(rc, msg, sizeof(msg));
    throw std::runtime_error(std::string(op) + ": " + msg);
}
static void cuda(CUresult rc, const char* op) {
    if (rc == CUDA_SUCCESS) return;
    const char* err = nullptr;
    cuGetErrorString(rc, &err);
    throw std::runtime_error(std::string(op) + ": " + (err ? err : "CUDA error"));
}
template<class T, void (*Free)(T**)>
struct Release { void operator()(T* value) const { Free(&value); } };
template<class T, void (*Free)(T**)> using Owned = std::unique_ptr<T, Release<T,Free>>;
using Frame = Owned<AVFrame,av_frame_free>;
using Packet = Owned<AVPacket,av_packet_free>;
using Codec = Owned<AVCodecContext,avcodec_free_context>;
using Buffer = Owned<AVBufferRef,av_buffer_unref>;
using Input = Owned<AVFormatContext,avformat_close_input>;
template<class T> T* required(T* ptr) { if (!ptr) throw std::bad_alloc(); return ptr; }

struct Scene {
    CUdeviceptr y{}, uv{}, layer{};
    int yp{}, uvp{}, w{}, h{}, left{}, top{}, width{}, height{}, full{}, bt709{};
    float brightness{};
    int stretch{};
    float crop_x{}, crop_y{};
};
static_assert(sizeof(Scene)==80);
struct Clip {
    int frames, loop;
    double seek;
    Scene scene;
    std::string file, texture;
};
struct DeviceTexture {
    CUdeviceptr ptr{};
    ~DeviceTexture() { if (ptr) cuMemFree(ptr); }
};
static AVPixelFormat cuda_format(AVCodecContext*, const AVPixelFormat* options) {
    for (; *options!=AV_PIX_FMT_NONE; ++options) if (*options==AV_PIX_FMT_CUDA) return *options;
    return AV_PIX_FMT_NONE;
}

struct DecodeProfile {
    double read_s=0, send_s=0, receive_s=0, seek_s=0;
    int64_t packets=0, frames=0;
};
static DecodeProfile decode_profile;

class VideoSource {
    Input input;
    Codec codec;
    AVStream* stream{};
    Packet packet{required(av_packet_alloc())};
    Frame current{required(av_frame_alloc())}, next{required(av_frame_alloc())};
    bool drained = false, started = false;
    int64_t last_target = AV_NOPTS_VALUE;
    bool decode() {
        av_frame_unref(next.get());
        for (;;) {
            auto step=Clock::now();
            int rc = avcodec_receive_frame(codec.get(),next.get());
            decode_profile.receive_s+=std::chrono::duration<double>(Clock::now()-step).count();
            if (rc==0) {
                ++decode_profile.frames;
                auto* pool = next->hw_frames_ctx ? reinterpret_cast<AVHWFramesContext*>(next->hw_frames_ctx->data) : nullptr;
                if (!pool || next->format!=AV_PIX_FMT_CUDA || pool->sw_format!=AV_PIX_FMT_NV12 ||
                    !next->data[0] || !next->data[1] || next->best_effort_timestamp==AV_NOPTS_VALUE)
                    throw std::runtime_error("Expected a timestamped 8-bit NV12 CUDA surface");
                return true;
            }
            if (rc==AVERROR_EOF) return false;
            if (rc!=AVERROR(EAGAIN)) check(rc,"receive decoded frame");
            if (drained) throw std::runtime_error("Decoder did not finish draining");
            do {
                av_packet_unref(packet.get());
                step=Clock::now();
                rc = av_read_frame(input.get(),packet.get());
                decode_profile.read_s+=std::chrono::duration<double>(Clock::now()-step).count();
                if (rc>=0) ++decode_profile.packets;
            } while (rc>=0 && packet->stream_index!=stream->index);
            if (rc==AVERROR_EOF) drained=true;
            else check(rc,"read compressed packet");
            step=Clock::now();
            check(avcodec_send_packet(codec.get(),drained ? nullptr : packet.get()),"send packet to NVDEC");
            decode_profile.send_s+=std::chrono::duration<double>(Clock::now()-step).count();
        }
    }
public:
    VideoSource(const std::string& path, AVBufferRef* device, bool prefetch) {
        AVFormatContext* raw = nullptr;
        check(avformat_open_input(&raw,path.c_str(),nullptr,nullptr),"open input");
        input.reset(raw);
        int idx = av_find_best_stream(raw,AVMEDIA_TYPE_VIDEO,-1,-1,nullptr,0);
        check(idx,"find video track");
        stream = raw->streams[idx];
        auto* decoder = avcodec_find_decoder(stream->codecpar->codec_id);
        if (!decoder) throw std::runtime_error("Decoder unavailable");
        codec.reset(required(avcodec_alloc_context3(decoder)));
        check(avcodec_parameters_to_context(codec.get(),stream->codecpar),"video parameters");
        codec->get_format = cuda_format;
        codec->hw_device_ctx = required(av_buffer_ref(device));
        codec->pkt_timebase = stream->time_base;
        codec->thread_count = 1;
        // The prefetch queue retains decoded surfaces until CUDA has read them.
        codec->hwaccel_flags |= AV_HWACCEL_FLAG_UNSAFE_OUTPUT;
        codec->extra_hw_frames = prefetch ? 6 : 4;
        check(avcodec_open2(codec.get(),decoder,nullptr),"open hardware decoder");
    }
    AVFrame* at(double seconds, bool loop) {
        int64_t tick = std::llround(seconds / av_q2d(stream->time_base));
        if (loop) {
            if (stream->duration<=0) throw std::runtime_error("Looping input needs a known duration");
            tick %= stream->duration;
        }
        tick += stream->start_time==AV_NOPTS_VALUE ? 0 : stream->start_time;
        if (!started || tick<last_target) {
            av_frame_unref(current.get()); av_frame_unref(next.get());
            auto step=Clock::now();
            check(av_seek_frame(input.get(),stream->index,tick,AVSEEK_FLAG_BACKWARD),"seek to source time");
            decode_profile.seek_s+=std::chrono::duration<double>(Clock::now()-step).count();
            avcodec_flush_buffers(codec.get());
            drained=false; started=true;
            if (!decode()) throw std::runtime_error("No frame at requested source time");
        }
        last_target=tick;
        while (next->buf[0] && (!current->buf[0] || next->best_effort_timestamp<=tick)) {
            av_frame_unref(current.get());
            av_frame_move_ref(current.get(),next.get());
            decode();
        }
        return current.get();
    }
};

class ActiveClip {
    Clip clip;
    DeviceTexture texture;
    std::unique_ptr<VideoSource> source;
public:
    ActiveClip(const Clip& spec, int w, int h, AVBufferRef* device, bool prefetch) : clip(spec) {
        std::vector<unsigned char> data(size_t(w)*h*4);
        std::ifstream file(fs::u8path(clip.texture),std::ios::binary);
        if (!file.read(reinterpret_cast<char*>(data.data()),data.size()))
            throw std::runtime_error("Cannot read prepared static RGBA layer");
        cuda(cuMemAlloc(&texture.ptr,data.size()),"allocate static layer");
        cuda(cuMemcpyHtoD(texture.ptr,data.data(),data.size()),"upload static layer");
        clip.scene.layer = texture.ptr;
        if (!clip.file.empty()) source = std::make_unique<VideoSource>(clip.file,device,prefetch);
    }
    Scene at(int frame, int fps, std::vector<Frame>* held=nullptr) {
        Scene s = clip.scene;
        if (!source) return s;
        AVFrame* f = source->at(clip.seek + double(frame)/fps,clip.loop);
        if (held) {
            Frame ref(required(av_frame_alloc()));
            check(av_frame_ref(ref.get(),f),"retain prefetched decoder frame");
            f=ref.get();
            held->push_back(std::move(ref));
        }
        s.y = reinterpret_cast<CUdeviceptr>(f->data[0]); s.uv = reinterpret_cast<CUdeviceptr>(f->data[1]);
        s.yp = f->linesize[0]; s.uvp = f->linesize[1]; s.w = f->width; s.h = f->height;
        s.full = f->color_range == AVCOL_RANGE_JPEG;
        if (f->colorspace!=AVCOL_SPC_BT709 && f->colorspace!=AVCOL_SPC_UNSPECIFIED &&
            f->colorspace!=AVCOL_SPC_SMPTE170M && f->colorspace!=AVCOL_SPC_BT470BG)
            throw std::runtime_error("Unsupported input color matrix");
        s.bt709 = f->colorspace==AVCOL_SPC_BT709;
        return s;
    }
};

struct PreparedFrame {
    Scene first{}, second{};
    float mix{};
    std::vector<Frame> decoded;
    std::shared_ptr<ActiveClip> first_clip, second_clip;
};

struct OutputCloser {
    void operator()(AVFormatContext* fmt) const { if (fmt->pb) avio_closep(&fmt->pb); avformat_free_context(fmt); }
};
class Encoder {
    std::unique_ptr<AVFormatContext,OutputCloser> output;
    Buffer pool;
    Codec codec;
    AVStream* stream{};
    Packet packet{required(av_packet_alloc())};
public:
    double send_s=0, receive_s=0, mux_s=0;
    Encoder(const char* path, AVBufferRef* device, int w, int h, int fps, int bitrate, const char* preset) {
        AVFormatContext* fmt = nullptr;
        check(avformat_alloc_output_context2(&fmt,nullptr,"mp4",path),"open MP4 muxer");
        output.reset(fmt);
        pool.reset(required(av_hwframe_ctx_alloc(device)));
        auto* frames = reinterpret_cast<AVHWFramesContext*>(pool->data);
        frames->format=AV_PIX_FMT_CUDA; frames->sw_format=AV_PIX_FMT_NV12; frames->width=w; frames->height=h;
        check(av_hwframe_ctx_init(pool.get()),"initialize CUDA output pool");
        const auto* encoder = avcodec_find_encoder_by_name("h264_nvenc");
        if (!encoder) throw std::runtime_error("h264_nvenc is unavailable");
        codec.reset(required(avcodec_alloc_context3(encoder)));
        codec->width=w; codec->height=h; codec->time_base={1,fps}; codec->framerate={fps,1};
        codec->pix_fmt=AV_PIX_FMT_CUDA; codec->hw_frames_ctx=required(av_buffer_ref(pool.get()));
        codec->bit_rate=bitrate; codec->colorspace=AVCOL_SPC_BT709; codec->color_range=AVCOL_RANGE_MPEG;
        codec->color_primaries=AVCOL_PRI_BT709; codec->color_trc=AVCOL_TRC_BT709;
        if (fmt->oformat->flags & AVFMT_GLOBALHEADER) codec->flags|=AV_CODEC_FLAG_GLOBAL_HEADER;
        check(av_opt_set(codec->priv_data,"preset",preset,0),"NVENC preset");
        check(av_opt_set(codec->priv_data,"tune","hq",0),"NVENC tune");
        check(avcodec_open2(codec.get(),encoder,nullptr),"open NVENC");
        stream=required(avformat_new_stream(fmt,nullptr));
        stream->time_base=codec->time_base; stream->avg_frame_rate=codec->framerate;
        check(avcodec_parameters_from_context(stream->codecpar,codec.get()),"mux parameters");
        check(avio_open(&fmt->pb,path,AVIO_FLAG_WRITE),"open output");
        check(avformat_write_header(fmt,nullptr),"write MP4 header");
    }
    Frame surface(int pts) {
        Frame frame(required(av_frame_alloc()));
        check(av_hwframe_get_buffer(pool.get(),frame.get(),0),"get NVENC input surface");
        frame->pts=pts; frame->duration=1; frame->time_base=codec->time_base;
        return frame;
    }
    void send(AVFrame* frame) {
        auto step=Clock::now();
        check(avcodec_send_frame(codec.get(),frame),"submit surface to NVENC");
        send_s+=std::chrono::duration<double>(Clock::now()-step).count();
        for (;;) {
            step=Clock::now();
            int rc=avcodec_receive_packet(codec.get(),packet.get());
            receive_s+=std::chrono::duration<double>(Clock::now()-step).count();
            if (rc==AVERROR_EOF || rc==AVERROR(EAGAIN)) break;
            check(rc,"receive encoded packet");
            step=Clock::now();
            packet->duration=1;
            av_packet_rescale_ts(packet.get(),codec->time_base,stream->time_base);
            packet->stream_index=stream->index;
            check(av_interleaved_write_frame(output.get(),packet.get()),"mux packet");
            mux_s+=std::chrono::duration<double>(Clock::now()-step).count();
        }
        if (!frame) check(av_write_trailer(output.get()),"finish MP4");
    }
};

static void render(const char* plan,const char* module,const char* output,
                   bool prefetch=false,bool full_pipeline=false) {
    prefetch = prefetch || full_pipeline;
    auto native_start=Clock::now();
    std::ifstream input(fs::u8path(plan));
    int w,h,fps,fade,bitrate,count;
    std::string preset;
    if (!(input>>w>>h>>fps>>fade>>bitrate>>preset>>count) || w<2 || h<2 || w%2 || h%2 ||
        fps<1 || fade<0 || count<1) throw std::runtime_error("Invalid render plan");
    std::vector<Clip> clips(count);
    std::vector<int> starts(count);
    for (int i=0;i<count;++i) {
        auto& c=clips[i]; auto& s=c.scene;
        if (!(input>>c.frames>>c.seek>>c.loop>>s.left>>s.top>>s.width>>s.height>>s.brightness>>
              s.crop_x>>s.crop_y>>
              std::quoted(c.file)>>std::quoted(c.texture)) || c.frames<=0 ||
              (count>1 && (c.frames<=fade || (i>0 && i+1<count && c.frames<2*fade))))
            throw std::runtime_error("Invalid clip or overlapping three-way transition");
        if (i) starts[i]=starts[i-1]+clips[i-1].frames-fade;
        s.stretch=c.loop;
        c.texture=(fs::u8path(plan).parent_path()/fs::u8path(c.texture)).u8string();
    }
    AVBufferRef* raw=nullptr;
    check(av_hwdevice_ctx_create(&raw,AV_HWDEVICE_TYPE_CUDA,"0",nullptr,0),"create CUDA device");
    Buffer device(raw);
    auto* hw=reinterpret_cast<AVHWDeviceContext*>(raw->data);
    auto* cu=reinterpret_cast<AVCUDADeviceContext*>(hw->hwctx);
    cuda(cuCtxPushCurrent(cu->cuda_ctx),"activate FFmpeg CUDA context");
    struct Pop { ~Pop(){ CUcontext ignored; cuCtxPopCurrent(&ignored); } } pop;
    CUmodule mod{};
    if (module) {
        cuda(cuModuleLoad(&mod,module),"load compiled CUDA module");
    }
#ifdef EMBED_CUDA_KERNEL
    else {
        CUdevice gpu;
        int major, minor;
        cuda(cuCtxGetDevice(&gpu),"get active GPU");
        cuda(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, gpu),"GPU architecture");
        cuda(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, gpu),"GPU architecture");
        const unsigned char* kernel = portable_ptx;
        for (const auto& image : kernels)
            if (major == image.major && minor >= image.minor) kernel = image.data;
        cuda(cuModuleLoadData(&mod,kernel),"load embedded CUDA compositor");
    }
#endif
    struct Unload { CUmodule m; ~Unload(){cuModuleUnload(m);} } unload{mod};
    CUfunction kernel;
    cuda(cuModuleGetFunction(&kernel,mod,"compose"),"find compose kernel");
    Encoder encoder(output,device.get(),w,h,fps,bitrate,preset.c_str());
    int total=starts.back()+clips.back().frames;
    auto start=Clock::now();
    auto seconds=[](Clock::time_point from,Clock::time_point to){
        return std::chrono::duration<double>(to-from).count();
    };
    double source_s=0, open_s=0, sample_s=0, surface_s=0, launch_s=0, sync_s=0, encode_s=0;
    double producer_wait_s=0, producer_s=0, encode_queue_wait_s=0, flush_s=0;
    if (prefetch) {
    std::deque<Frame> encode_ready;
    std::mutex encode_mutex;
    std::condition_variable encode_available, encode_space;
    bool encode_done=false, encode_cancel=false;
    std::exception_ptr encode_error;
    std::thread encode_worker;
    if (full_pipeline) encode_worker=std::thread([&]{
        try {
            cuda(cuCtxPushCurrent(cu->cuda_ctx),"activate encoder CUDA context");
            struct PopEncoder { ~PopEncoder(){CUcontext ignored; cuCtxPopCurrent(&ignored);} } pop_encoder;
            bool aborted=false;
            for (;;) {
                Frame frame;
                {
                    std::unique_lock<std::mutex> lock(encode_mutex);
                    encode_available.wait(lock,[&]{return encode_done || !encode_ready.empty();});
                    if (encode_cancel) { aborted=true; break; }
                    if (encode_ready.empty()) break;
                    frame=std::move(encode_ready.front()); encode_ready.pop_front();
                }
                encode_space.notify_one();
                auto phase=Clock::now();
                encoder.send(frame.get());
                encode_s+=seconds(phase,Clock::now());
            }
            if (!aborted) {
                auto phase=Clock::now();
                encoder.send(nullptr);
                flush_s=seconds(phase,Clock::now());
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(encode_mutex);
            encode_error=std::current_exception();
            encode_space.notify_all();
        }
    });
    auto finish_encoder=[&](bool abort){
        if (!encode_worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(encode_mutex);
            encode_done=true;
            encode_cancel=abort;
        }
        encode_available.notify_all();
        encode_worker.join();
    };
    std::deque<PreparedFrame> ready;
    std::mutex ready_mutex;
    std::condition_variable ready_available, ready_space;
    bool producer_done=false, cancel=false;
    std::exception_ptr producer_error;
    std::thread producer;
    try { producer=std::thread([&]{
        try {
            cuda(cuCtxPushCurrent(cu->cuda_ctx),"activate prefetch CUDA context");
            struct PopProducer { ~PopProducer(){CUcontext ignored; cuCtxPopCurrent(&ignored);} } pop_producer;
            std::vector<std::shared_ptr<ActiveClip>> live(count);
            int active=0;
            auto scene=[&](int i,int n,PreparedFrame& item){
                auto phase=Clock::now();
                if (!live[i]) {
                    live[i]=std::make_shared<ActiveClip>(clips[i],w,h,device.get(),true);
                    open_s+=seconds(phase,Clock::now());
                }
                phase=Clock::now();
                Scene result=live[i]->at(n-starts[i],fps,&item.decoded);
                sample_s+=seconds(phase,Clock::now());
                return result;
            };
            for (int n=0;n<total;++n) {
                if (n==starts[active]+clips[active].frames) live[active++].reset();
                PreparedFrame item;
                item.first=scene(active,n,item);
                item.first_clip=live[active];
                if (active+1<count && n>=starts[active+1]) {
                    item.second=scene(active+1,n,item);
                    item.second_clip=live[active+1];
                    item.mix=float(n-starts[active+1])/fade;
                }
                auto phase=Clock::now();
                {
                    std::unique_lock<std::mutex> lock(ready_mutex);
                    ready_space.wait(lock,[&]{return ready.size()<2 || cancel;});
                    if (cancel) break;
                    ready.push_back(std::move(item));
                }
                producer_wait_s+=seconds(phase,Clock::now());
                ready_available.notify_one();
            }
        } catch (...) {
            producer_error=std::current_exception();
        }
        producer_s=seconds(start,Clock::now());
        {
            std::lock_guard<std::mutex> lock(ready_mutex);
            producer_done=true;
        }
        ready_available.notify_all();
    }); } catch (...) {
        finish_encoder(true);
        throw;
    }
    try {
    for (int n=0;n<total;++n) {
        auto phase=Clock::now();
        PreparedFrame item;
        {
            std::unique_lock<std::mutex> lock(ready_mutex);
            ready_available.wait(lock,[&]{return !ready.empty() || producer_done;});
            if (ready.empty()) {
                if (producer_error) std::rethrow_exception(producer_error);
                throw std::runtime_error("Prefetch ended before the last output frame");
            }
            item=std::move(ready.front()); ready.pop_front();
        }
        ready_space.notify_one();
        auto now=Clock::now(); source_s+=seconds(phase,now); phase=now;
        Frame out=encoder.surface(n);
        now=Clock::now(); surface_s+=seconds(phase,now); phase=now;
        void* args[]={&item.first,&item.second,&item.mix,&out->data[0],&out->data[1],
                      &out->linesize[0],&out->linesize[1],&w,&h};
        cuda(cuLaunchKernel(kernel,(w+31)/32,(h+15)/16,1,16,8,1,0,cu->stream,args,nullptr),"compose into encoder surface");
        now=Clock::now(); launch_s+=seconds(phase,now); phase=now;
        cuda(cuStreamSynchronize(cu->stream),"wait for completed NV12 surface");
        now=Clock::now(); sync_s+=seconds(phase,now); phase=now;
        if (full_pipeline) {
            auto queued=Clock::now();
            {
                std::unique_lock<std::mutex> lock(encode_mutex);
                encode_space.wait(lock,[&]{return encode_ready.size()<2 || encode_error;});
                if (encode_error) std::rethrow_exception(encode_error);
                encode_ready.push_back(std::move(out));
            }
            encode_queue_wait_s+=seconds(queued,Clock::now());
            encode_available.notify_one();
        } else {
            encoder.send(out.get());
            encode_s+=seconds(phase,Clock::now());
        }
        if ((n+1)%fps==0 || n+1==total) std::cout<<"progress "<<n+1<<" "<<total<<std::endl;
    }
    } catch (...) {
        {
            std::lock_guard<std::mutex> lock(ready_mutex);
            cancel=true;
        }
        ready_space.notify_all();
        producer.join();
        finish_encoder(true);
        throw;
    }
    producer.join();
    if (producer_error) {
        finish_encoder(true);
        std::rethrow_exception(producer_error);
    }
    finish_encoder(false);
    if (encode_error) std::rethrow_exception(encode_error);
    } else {
        std::vector<std::unique_ptr<ActiveClip>> live(count);
        int oldest=0;
        auto scene=[&](int i,int n){
            auto phase=Clock::now();
            if (!live[i]) {
                live[i]=std::make_unique<ActiveClip>(clips[i],w,h,device.get(),false);
                open_s+=seconds(phase,Clock::now());
            }
            phase=Clock::now();
            Scene result=live[i]->at(n-starts[i],fps);
            sample_s+=seconds(phase,Clock::now());
            return result;
        };
        for (int n=0;n<total;++n) {
            auto phase=Clock::now();
            if (n==starts[oldest]+clips[oldest].frames) live[oldest++].reset();
            Scene a=scene(oldest,n), b{};
            float mix=0;
            if (oldest+1<count && n>=starts[oldest+1]) {
                b=scene(oldest+1,n);
                mix=float(n-starts[oldest+1])/fade;
            }
            auto now=Clock::now(); source_s+=seconds(phase,now); phase=now;
            Frame out=encoder.surface(n);
            now=Clock::now(); surface_s+=seconds(phase,now); phase=now;
            void* args[]={&a,&b,&mix,&out->data[0],&out->data[1],&out->linesize[0],&out->linesize[1],&w,&h};
            cuda(cuLaunchKernel(kernel,(w+31)/32,(h+15)/16,1,16,8,1,0,cu->stream,args,nullptr),"compose into encoder surface");
            now=Clock::now(); launch_s+=seconds(phase,now); phase=now;
            cuda(cuStreamSynchronize(cu->stream),"wait for completed NV12 surface");
            now=Clock::now(); sync_s+=seconds(phase,now); phase=now;
            encoder.send(out.get());
            encode_s+=seconds(phase,Clock::now());
            if ((n+1)%fps==0 || n+1==total) std::cout<<"progress "<<n+1<<" "<<total<<std::endl;
        }
    }
    auto flush_start=Clock::now();
    if (!full_pipeline) encoder.send(nullptr);
    auto finished=Clock::now();
    if (!full_pipeline) flush_s=seconds(flush_start,finished);
    double elapsed=seconds(start,finished);
    std::cout<<"frames="<<total<<" static_uploads="<<count<<" native_loop_s="<<elapsed<<" fps="<<total/elapsed<<"\n";
    std::cout<<std::fixed<<std::setprecision(6)<<"profile pipeline="<<(prefetch ? 1 : 0)
             <<" full_pipeline="<<(full_pipeline ? 1 : 0)
             <<" setup_s="<<seconds(native_start,start)
             <<" source_s="<<source_s<<" open_s="<<open_s<<" sample_s="<<sample_s
             <<" producer_s="<<producer_s<<" producer_wait_s="<<producer_wait_s
             <<" encode_queue_wait_s="<<encode_queue_wait_s
             <<" surface_s="<<surface_s<<" launch_s="<<launch_s
             <<" sync_s="<<sync_s<<" encode_s="<<encode_s<<" flush_s="<<flush_s
             <<" send_s="<<encoder.send_s<<" receive_s="<<encoder.receive_s
             <<" mux_s="<<encoder.mux_s
             <<" read_s="<<decode_profile.read_s<<" decode_send_s="<<decode_profile.send_s
             <<" decode_receive_s="<<decode_profile.receive_s<<" seek_s="<<decode_profile.seek_s
             <<" packets="<<decode_profile.packets<<" decoded_frames="<<decode_profile.frames
             <<" other_s="<<elapsed-source_s-surface_s-launch_s-sync_s
                                  -(full_pipeline ? 0 : encode_s)-flush_s<<"\n";
}
int main(int argc,char** argv) {
    try {
#ifdef EMBED_CUDA_KERNEL
        if (argc==2 && std::string(argv[1])=="--capabilities") {
            std::cout<<"av1_nvdec="<<(avcodec_find_decoder(AV_CODEC_ID_AV1) ? 1 : 0)<<"\n";
            std::cout<<"wide_crop=1\n";
            std::cout<<"decoder_prefetch=1\n";
            std::cout<<"full_pipeline=1\n";
            return 0;
        }
        if (argc==4 && std::string(argv[1])=="--pipeline") {
            render(argv[2],nullptr,argv[3],true,true);
            return 0;
        }
        if (argc==4 && std::string(argv[1])=="--prefetch") {
            render(argv[2],nullptr,argv[3],true);
            return 0;
        }
        if (argc==3) { render(argv[1],nullptr,argv[2]); return 0; }
#endif
        if (argc!=4) throw std::runtime_error("Usage: render plan.txt [compose.cubin] output.mp4");
        render(argv[1],argv[2],argv[3]);
        return 0;
    } catch (const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
}
