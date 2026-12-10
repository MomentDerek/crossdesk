#include <libyuv.h>
#include <display_stream_id.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <string_view>
#include <string>
#include <utility>
#include <vector>

#include "nv12_scaler.h"
#include "rd_log.h"
#include "platform/video_renderer.h"
#include "runtime/gui_runtime.h"
#include "runtime/peer_event_handler.h"

namespace crossdesk {
namespace {

constexpr auto kBackgroundSnapshotInterval = std::chrono::seconds(1);

template <typename Fn>
class ScopedExit {
 public:
  explicit ScopedExit(Fn fn) : fn_(std::move(fn)) {}
  ~ScopedExit() {
    try {
      fn_();
    } catch (...) {
      // Preview conversion must never escape the native media callback.
    }
  }

 private:
  Fn fn_;
};

const MiniRtcNativeVideoFrame* GetNativeVideoFrame(const MiniRtcVideoFrame* frame) {
  if (!frame || !frame->native_frame) {
    return nullptr;
  }
  const auto* native = frame->native_frame;
  return native->struct_size >=
                     static_cast<uint32_t>(sizeof(MiniRtcNativeVideoFrame)) &&
                 native->owner && native->copy_to_nv12
             ? native
             : nullptr;
}

}  // namespace

void PeerEventHandler::OnReceiveVideoBuffer(
    const MiniRtcVideoFrame* video_frame, const char* user_id, size_t user_id_size,
    const char* src_id, size_t src_id_size, void* user_data) {
  auto* handler = static_cast<PeerEventHandler*>(user_data);
  if (!handler) return;
  auto callback = handler->EnterCallback();
  if (!callback || !handler->DataAllowed()) return;
  GuiRuntime* runtime = &handler->owner_;
  if (!video_frame) {
    return;
  }

  std::string remote_id = handler->ConnectionKey(user_id, user_id_size);
  auto props = runtime->FindRemoteSession(remote_id);
  if (!props) return;

  if (props->connection_established_) {
    const int selected = props->selected_display_.load();
    const auto source = src_id ? std::string_view(src_id, src_id_size) : std::string_view{};
    if (!props->display_windows_.Deliver(source, selected, *video_frame)) return;
    const auto timing_now = VideoLatencyFrame::Clock::now();
    // Pair the clocks before preview conversion so its cost is included.
    const auto local_now_us = MiniRtcGetSystemTimeMicros(
        handler->IsDirect() ? handler->DirectPeer() : props->peer_);
    if (local_now_us > 0) {
      // Decoder callbacks may run on multiple threads. Keep one aggregate per
      // callback thread and report capture-to-complete, decode and handoff
      // separately so network recovery is not confused with UI presentation.
      thread_local int64_t last_stage_log_us = 0;
      thread_local uint64_t stage_frames = 0;
      thread_local int64_t complete_total_us = 0;
      thread_local int64_t complete_max_us = 0;
      thread_local int64_t decode_total_us = 0;
      thread_local int64_t decode_max_us = 0;
      thread_local int64_t handoff_total_us = 0;
      thread_local int64_t handoff_max_us = 0;
      const int64_t captured_us =
          static_cast<int64_t>(video_frame->captured_timestamp);
      const int64_t received_us =
          static_cast<int64_t>(video_frame->received_timestamp);
      const int64_t decoded_us =
          static_cast<int64_t>(video_frame->decoded_timestamp);
      const int64_t complete_us = received_us - captured_us;
      const int64_t decode_us = decoded_us - received_us;
      const int64_t handoff_us = local_now_us - decoded_us;
      if (captured_us > 0 && received_us >= captured_us && decoded_us >= received_us &&
          local_now_us >= decoded_us && complete_us <= 5'000'000 &&
          decode_us <= 5'000'000 && handoff_us <= 5'000'000) {
        ++stage_frames;
        complete_total_us += complete_us;
        complete_max_us = std::max(complete_max_us, complete_us);
        decode_total_us += decode_us;
        decode_max_us = std::max(decode_max_us, decode_us);
        handoff_total_us += handoff_us;
        handoff_max_us = std::max(handoff_max_us, handoff_us);
      }
      if (last_stage_log_us == 0) last_stage_log_us = local_now_us;
      if (local_now_us - last_stage_log_us >= 1'000'000) {
        if (stage_frames != 0) {
          LOG_INFO("Video frame stages: remote={} frames={} "
                   "capture_to_complete_avg_ms={} max={} "
                   "complete_to_decode_avg_ms={} max={} "
                   "decode_to_callback_avg_ms={} max={}",
                   remote_id, stage_frames,
                   complete_total_us / static_cast<int64_t>(stage_frames) / 1000,
                   complete_max_us / 1000,
                   decode_total_us / static_cast<int64_t>(stage_frames) / 1000,
                   decode_max_us / 1000,
                   handoff_total_us / static_cast<int64_t>(stage_frames) / 1000,
                   handoff_max_us / 1000);
        }
        last_stage_log_us = local_now_us;
        stage_frames = 0;
        complete_total_us = decode_total_us = handoff_total_us = 0;
        complete_max_us = decode_max_us = handoff_max_us = 0;
      }
    }
    const auto* received_native = GetNativeVideoFrame(video_frame);
    const auto width = received_native ? received_native->width : video_frame->width;
    const auto height = received_native ? received_native->height : video_frame->height;
    if (props->received_display_ != selected && width > 0 && height > 0 &&
        (received_native || (video_frame->data && video_frame->size)) &&
        (source == MakeDisplayStreamId(selected) ||
         (!props->display_windows_.RoutesByDisplay() && !source.starts_with("Display"))))
      props->received_display_ = selected;
    props->received_video_stats_.Record(width, height, timing_now);
    // Convert only visible thumbnails, off the UI thread. A session retains
    // one latest RGBA image, not an unbounded queue of frames.
    const int preview_width = props->gallery_preview_width_.load();
    // Multiple video streams may decode concurrently for the same session.
    // Serialize access to the shared conversion buffers. Visible previews
    // consume incoming frames at the negotiated interactive cadence.
    // The interactive frame must reach the renderer before thumbnail copy,
    // scaling and conversion. Run this when the callback returns, after the
    // main-frame submission path, rather than blocking it up front.
    ScopedExit deferred_preview([&] {
      std::unique_lock conversion_lock(props->gallery_conversion_mutex_,
                                       std::defer_lock);
      if (preview_width > 0)
        conversion_lock.lock();
      if (conversion_lock.owns_lock()) {
        const auto gallery_timing = props->gallery_video_latency_->Frame(
            video_frame->captured_timestamp, local_now_us, timing_now);
        const auto *native = GetNativeVideoFrame(video_frame);
        const int w = native ? native->width : video_frame->width;
        const int h = native ? native->height : video_frame->height;
        if (w > 0 && h > 0 && w <= 16384 && h <= 16384 && !(w % 2) &&
            !(h % 2)) {
          const size_t bytes = static_cast<size_t>(w) * h * 3 / 2;
          const uint8_t *data =
              reinterpret_cast<const uint8_t *>(video_frame->data);
          if (native) {
            props->gallery_nv12_.resize(bytes);
            data = native->copy_to_nv12(native->owner,
                                        props->gallery_nv12_.data(), bytes) == 0
                       ? props->gallery_nv12_.data()
                       : nullptr;
          } else if (video_frame->size < bytes)
            data = nullptr;
          if (data) {
            const double scale = std::min(
                {1.0, double(preview_width) / w, double(preview_width) / h});
            const int dw = std::max(2, int(w * scale) & ~1);
            const int dh = std::max(2, int(h * scale) & ~1);
            auto &scaled = props->gallery_scaled_;
            scaled.resize(static_cast<size_t>(dw) * dh * 3 / 2);
            if (ScaleNv12ViaI420(data, w, data + w * h, w, w, h, scaled.data(),
                                 dw, scaled.data() + dw * dh, dw, dw, dh,
                                 libyuv::kFilterBilinear,
                                 &props->gallery_scratch_) == 0) {
              auto rgba = std::make_shared<std::vector<unsigned char>>(
                  static_cast<size_t>(dw) * dh * 4);
              if (libyuv::NV12ToABGR(scaled.data(), dw, scaled.data() + dw * dh,
                                     dw, rgba->data(), dw * 4, dw, dh) == 0) {
                std::lock_guard lock(props->gallery_frame_mutex_);
                props->gallery_rgba_ = std::move(rgba);
                props->gallery_width_ = dw;
                props->gallery_height_ = dh;
                props->gallery_frame_at_ = timing_now;
                props->gallery_frame_timing_ = gallery_timing;
                ++props->gallery_sequence_;
              }
            }
          }
        }
      }
    });
    // A wall-only session does not need a second full-resolution CPU buffer.
    if (props->wall_managed_ && !props->stream_window_open_) {
      {
        std::lock_guard lock(props->video_frame_mutex_);
        props->video_width_ = video_frame->width;
        props->video_height_ = video_frame->height;
      }
      props->streaming_ = true;
      return;
    }
    const auto timing = props->video_latency_->Frame(
        video_frame->captured_timestamp, local_now_us, timing_now);
    bool background_snapshot_only = false;
    auto native_renderer = props->GetVideoRenderer();
    if (native_renderer && native_renderer->IsActive()) {
      VideoRenderer::SubmitResult submit_result =
          VideoRenderer::SubmitResult::failed;
      if (const auto* native = GetNativeVideoFrame(video_frame)) {
        submit_result =
            native_renderer->SubmitNativeFrame(remote_id, *native, timing);
        // A CPU NV12 native frame is valid MiniRTC input, but the macOS Metal
        // fast path only accepts CVPixelBuffer. Materialize it when that path
        // rejects a software decoder's descriptor. This also supports peers
        // using CPU decoding when their platform hardware decoder is unavailable.
        if (submit_result == VideoRenderer::SubmitResult::failed &&
            native->type == MiniRtcNativeVideoFrameCpuNv12) {
          const size_t frame_size =
              static_cast<size_t>(native->width) * native->height * 3U / 2U;
          // Different display decoders may overlap while switching screens.
          thread_local std::vector<uint8_t> fallback;
          if (fallback.size() != frame_size) fallback.resize(frame_size);
          if (native->copy_to_nv12(native->owner, fallback.data(),
                                   fallback.size()) == 0) {
            submit_result = native_renderer->SubmitNv12(
                remote_id, fallback.data(), fallback.size(),
                static_cast<int>(native->width),
                static_cast<int>(native->height), timing);
          }
        }
      } else
      {
        submit_result = native_renderer->SubmitNv12(
            remote_id, reinterpret_cast<const uint8_t*>(video_frame->data),
            video_frame->size, video_frame->width, video_frame->height, timing);
      }
      if (submit_result == VideoRenderer::SubmitResult::submitted) {
        std::lock_guard<std::mutex> lock(props->video_frame_mutex_);
        const bool size_changed = (props->video_width_ != video_frame->width) ||
                                  (props->video_height_ != video_frame->height);
        if (size_changed) {
          props->render_rect_dirty_ = true;
        }
        props->video_width_ = video_frame->width;
        props->video_height_ = video_frame->height;
        props->video_size_ = video_frame->size;
        // Once the native renderer owns the current stream, do not leave an
        // older CPU frame ahead of the renderer's close snapshot.
        props->front_frame_.reset();
        props->back_frame_.reset();
        props->thumbnail_frame_.reset();
        props->thumbnail_width_ = 0;
        props->thumbnail_height_ = 0;
        props->background_snapshot_time_ = {};
        ++props->video_frame_sequence_;
        props->streaming_ = true;
        runtime->NotifyVideoFrameReady(*props);
        return;
      }
      if (submit_result == VideoRenderer::SubmitResult::dropped ||
          (submit_result == VideoRenderer::SubmitResult::failed &&
           native_renderer->IsActive())) {
        // Keep presenting the last native frame. A later decoded frame can
        // reuse an active renderer. If rendering disabled it concurrently,
        // continue below to materialize this frame for the CPU fallback.
        props->streaming_ = true;
        return;
      }
      if (submit_result == VideoRenderer::SubmitResult::not_selected) {
        background_snapshot_only = true;
      }
    }
    {
      std::lock_guard<std::mutex> lock(props->video_frame_mutex_);
      const auto now = std::chrono::steady_clock::now();
      if (background_snapshot_only && props->thumbnail_frame_ &&
          !props->thumbnail_frame_->empty() &&
          props->background_snapshot_time_ !=
              std::chrono::steady_clock::time_point{} &&
          now - props->background_snapshot_time_ <
              kBackgroundSnapshotInterval) {
        props->streaming_ = true;
        return;
      }

      size_t frame_size = video_frame->size;
      const MiniRtcNativeVideoFrame* native_frame =
          GetNativeVideoFrame(video_frame);
      if (native_frame) {
        frame_size = static_cast<size_t>(native_frame->width) *
                     native_frame->height * 3U / 2U;
      }
      if (frame_size == 0) {
        return;
      }

      // Allocate a third buffer only while the UI still owns the old snapshot.
      if (!props->back_frame_ || props->back_frame_.use_count() != 1) {
        props->back_frame_ =
            std::make_shared<std::vector<unsigned char>>(frame_size);
      }
      if (props->back_frame_->size() != frame_size) {
        props->back_frame_->resize(frame_size);
      }

      if (native_frame) {
        if (native_frame->copy_to_nv12(
                native_frame->owner, props->back_frame_->data(),
                props->back_frame_->size()) != 0) {
          return;
        }
      } else
      {
        if (!video_frame->data || video_frame->size < frame_size) {
          return;
        }
        std::memcpy(props->back_frame_->data(), video_frame->data, frame_size);
      }

      const bool size_changed = (props->video_width_ != video_frame->width) ||
                                (props->video_height_ != video_frame->height);
      if (size_changed) {
        props->render_rect_dirty_ = true;
      }

      props->video_width_ = video_frame->width;
      props->video_height_ = video_frame->height;
      props->video_size_ = frame_size;

      props->front_frame_.swap(props->back_frame_);
      props->video_frame_timing_ = timing;
      props->thumbnail_frame_ = props->front_frame_;
      props->thumbnail_width_ = video_frame->width;
      props->thumbnail_height_ = video_frame->height;
      if (background_snapshot_only) {
        props->background_snapshot_time_ = now;
      }
      ++props->video_frame_sequence_;
    }

    props->streaming_ = true;
    if (background_snapshot_only) {
      return;
    }
    runtime->NotifyVideoFrameReady(*props);
  }
}

void PeerEventHandler::OnReceiveAudioBuffer(
    const char* data, size_t size, const char* user_id, size_t user_id_size,
    const char* src_id, size_t src_id_size, void* user_data) {
  auto* handler = static_cast<PeerEventHandler*>(user_data);
  if (!handler) return;
  auto callback = handler->EnterCallback();
  if (!callback || !handler->DataAllowed()) return;
  GuiRuntime* runtime = &handler->owner_;
  if (src_id && std::string_view(src_id, src_id_size) == kMicrophoneStream) {
    runtime->ReceiveMicrophoneAudio(handler->ConnectionKey(user_id, user_id_size),
                                    handler, data, size);
    return;
  }
  if (runtime->unattended_host_) {
    return;
  }

  std::lock_guard delivery_lock(runtime->audio_delivery_mutex_);
  const auto session =
      runtime->FindRemoteSession(handler->ConnectionKey(user_id, user_id_size));
  if (!session || session->closing_ || !session->audio_allowed_.load()) return;

  runtime->devices_.PushAudio(session->remote_id_, data, size);
}

}  // namespace crossdesk
