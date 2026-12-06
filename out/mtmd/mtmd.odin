#+build linux amd64, windows amd64
package mtmd

import "../ggml"
import "../llama"

input_chunk_type :: enum u32 {INPUT_CHUNK_TYPE_TEXT = 0, INPUT_CHUNK_TYPE_IMAGE = 1, INPUT_CHUNK_TYPE_AUDIO = 2, INPUT_CHUNK_TYPE_COUNT = 3 }
video_template :: enum u32 {VIDEO_TEMPLATE_DEFAULT = 0, VIDEO_TEMPLATE_LFM3 = 1, VIDEO_TEMPLATE_LFM3_OMNI = 2, VIDEO_TEMPLATE_QWEN3VL = 3 }
input_text :: struct {
    text: cstring,
    text_len: uint,
    add_special: b8,
    parse_special: b8,
}
bitmap :: rawptr
input_part :: struct {
    text: ^input_text,
    bitmap_m: ^bitmap,
}
progress_callback :: #type proc "c" (progress: f32, user_data: rawptr) -> b8
backend_device :: rawptr
backend_dev_t :: ^backend_device
backend_sched_eval_callback :: #type proc "c" (t: ^ggml.tensor, ask: b8, user_data: rawptr) -> b8
context_params :: struct {
    use_gpu: b8,
    device: backend_dev_t,
    print_timings: b8,
    n_threads: i32,
    image_marker: cstring,
    media_marker: cstring,
    flash_attn_type: llama.flash_attn_type,
    warmup: b8,
    image_min_tokens: i32,
    image_max_tokens: i32,
    cb_eval: backend_sched_eval_callback,
    cb_eval_user_data: rawptr,
    batch_max_tokens: i32,
    progress_callback_m: progress_callback,
    progress_callback_user_data: rawptr,
}
video_config :: struct {
    tmpl: video_template,
    fps: f32,
    n_frames: i32,
    frame_width: i32,
    frame_height: i32,
}
bitmap_lazy_callback :: #type proc "c" (chunk_idx: uint, user_data: rawptr, out_bitmap: ^^bitmap, out_text: ^cstring) -> i32
decoder_pos :: struct {
    t: u32,
    x: u32,
    y: u32,
    z: u32,
}
caps :: struct {
    inp_vision: b8,
    inp_audio: b8,
    gen_audio: b8,
}
audio_stream_params :: struct {
    step_ms: i32,
    prompt: ^llama.token,
    n_prompt: uint,
}
gen_audio_type :: enum u32 {GEN_AUDIO_TYPE_NONE = 0, GEN_AUDIO_TYPE_QWEN3TTS = 1, GEN_AUDIO_TYPE_POCKETTTS = 2, GEN_AUDIO_TYPE_SOPRANO = 3, GEN_AUDIO_TYPE_LFM3A = 4, GEN_AUDIO_TYPE_CHATTERBOX = 5, GEN_AUDIO_TYPE_DRAMA3 = 6, GEN_AUDIO_TYPE_ZONOS3 = 7, GEN_AUDIO_TYPE_YUE2 = 8, GEN_AUDIO_TYPE_MINIMAX_MUSIC3 = 9, GEN_AUDIO_TYPE_FISH_S2 = 10, GEN_AUDIO_TYPE_MOSHI = 11, GEN_AUDIO_TYPE_KOKORO = 12, GEN_AUDIO_TYPE_TINY_VOCA = 13, GEN_AUDIO_TYPE_VOXCPM2 = 14 }
gen_audio_info :: struct {
    type: gen_audio_type,
    sample_rate: i32,
    n_channels: i32,
    model_variant: cstring,
    n_voices: i32,
}
gen_process_type :: enum u32 {GEN_PROCESS_TYPE_GEN_CODE = 0, GEN_PROCESS_TYPE_GEN_WAV = 1 }
gen_inp :: struct {
    type: gen_process_type,
    code0: i32,
    embd: ^f32,
    top_k: i32,
    top_p: f32,
    temp: f32,
    penalty_repeat: f32,
    penalty_last_n: i32,
    codes: [^]i32,
    n_codes: uint,
    feats: [^]f32,
    n_feats: uint,
    speed: f32,
    backbone_state: ^u8,
    backbone_state_size: uint,
    backbone_n_past: i32,
    n_steps: i32,
    cfg_scale: f32,
}
gen_out :: struct {
    codes: [^]i32,
    n_codes: uint,
    feats: [^]f32,
    n_feats: uint,
    embd: ^f32,
    is_eos: b8,
    audio: ^f32,
    n_samples: uint,
}
gen_state_params :: struct {
    seed: u32,
}
helper_video_stream_info :: struct {
    width: u32,
    height: u32,
    fps: f32,
    n_frames: i32,
    duration: f32,
}
open_func_ptr_anon_0 :: #type proc "c" (user_data: rawptr, path: cstring, buf: ^u8, len: uint, info: ^helper_video_stream_info) -> rawptr
start_func_ptr_anon_1 :: #type proc "c" (state: rawptr, width: u32, height: u32, fps: f32, fps_picked: ^b8) -> b8
read_frame_func_ptr_anon_2 :: #type proc "c" (state: rawptr, rgb: ^u8, width: u32, height: u32) -> b8
read_audio_func_ptr_anon_3 :: #type proc "c" (state: rawptr, sample_rate: i32, n_samples: [^]uint) -> ^f32
close_func_ptr_anon_4 :: #type proc "c" (state: rawptr)
helper_video_decoder :: struct {
    open: open_func_ptr_anon_0,
    start: start_func_ptr_anon_1,
    read_frame: read_frame_func_ptr_anon_2,
    read_audio: read_audio_func_ptr_anon_3,
    close: close_func_ptr_anon_4,
    user_data: rawptr,
}
helper_video_init_params :: struct {
    fps_target: f32,
    ffmpeg_bin_dir: cstring,
    timestamp_interval_ms: i64,
    no_soundtrack: b8,
    decoder: ^helper_video_decoder,
}
helper_init_opt :: struct {
    video_params: helper_video_init_params,
}
helper_video :: struct #packed {}
helper_bitmap_wrapper :: struct {
    bitmap_m: ^bitmap,
    video_ctx: ^helper_video,
}
helper_media_type :: enum u32 {HELPER_MEDIA_TYPE_UNKNOWN = 0, HELPER_MEDIA_TYPE_IMAGE = 1, HELPER_MEDIA_TYPE_AUDIO = 2, HELPER_MEDIA_TYPE_VIDEO = 3 }
helper_media_meta :: struct {
    type: helper_media_type,
    width: u32,
    height: u32,
    sample_rate: i32,
    duration: f32,
    n_frames: i32,
}
helper_embd_batch :: struct {
    n_tokens: i32,
    embd: ^f32,
    n_embd: i32,
    pos: [^]llama.pos,
    n_pos: i32,
    seq_id: llama.seq_id,
}
helper_post_decode_callback :: #type proc "c" (batch_p: ^helper_embd_batch, user_data: rawptr) -> i32
helper_video_info :: struct {
    width: u32,
    height: u32,
    fps: f32,
    n_frames: i32,
}
helper_cap :: struct {
    chat: b8,
    vision: b8,
    audio: b8,
    video: b8,
    audio_stream_m: b8,
    audio_duplex: b8,
    text_gen: b8,
    audio_gen: b8,
    audio_gen_spk_ref: b8,
}
helper_gen_audio_outtype :: enum u32 {HELPER_GEN_AUDIO_OUTTYPE_PCM = 0, HELPER_GEN_AUDIO_OUTTYPE_WAV = 1 }
helper_gen_audio_out_mode :: enum u32 {HELPER_GEN_AUDIO_OUT_AUTO = 0, HELPER_GEN_AUDIO_OUT_TEXT = 1, HELPER_GEN_AUDIO_OUT_AUDIO = 2, HELPER_GEN_AUDIO_OUT_MIXED = 3 }
helper_gen_audio_inp :: struct {
    stream: b8,
    seq_id: llama.seq_id,
    prompt: cstring,
    prompt_len: uint,
    n_past: i32,
    out_mode: helper_gen_audio_out_mode,
    speaker_ref: ^bitmap,
    speaker_ref_text: cstring,
    lang: cstring,
    top_k: i32,
    top_p: f32,
    temp: f32,
    seed: u32,
    speed: f32,
    loudness: f32,
    cfg_scale: f32,
    flow_steps: i32,
    out_type: helper_gen_audio_outtype,
}
helper_resampler :: struct #packed {}
helper_gen_audio :: struct #packed {}
context_ :: rawptr
input_chunk :: rawptr
input_chunks :: rawptr
image_tokens :: rawptr
batch :: rawptr
audio_stream :: rawptr
gen_state :: rawptr

@(default_calling_convention = "c")
foreign mtmd_runic {
    @(link_name = "mtmd_default_marker")
    default_marker :: proc() -> cstring ---

    @(link_name = "mtmd_context_params_default")
    context_params_default :: proc() -> context_params ---

    @(link_name = "mtmd_init_from_file")
    init_from_file :: proc(mmproj_fname: cstring, text_model: ^llama.model, ctx_params: context_params) -> ^context_ ---

    @(link_name = "mtmd_free")
    free :: proc(ctx: ^context_) ---

    @(link_name = "mtmd_decode_use_non_causal")
    decode_use_non_causal :: proc(ctx: ^context_, chunk: ^input_chunk) -> b8 ---

    @(link_name = "mtmd_decode_use_mrope")
    decode_use_mrope :: proc(ctx: ^context_) -> b8 ---

    @(link_name = "mtmd_support_vision")
    support_vision :: proc(ctx: ^context_) -> b8 ---

    @(link_name = "mtmd_support_audio")
    support_audio :: proc(ctx: ^context_) -> b8 ---

    @(link_name = "mtmd_get_audio_sample_rate")
    get_audio_sample_rate :: proc(ctx: ^context_) -> i32 ---

    @(link_name = "mtmd_get_video_config")
    get_video_config :: proc(ctx: ^context_, src_width: i32, src_height: i32, src_n_frames: i32, src_fps: f32) -> video_config ---

    @(link_name = "mtmd_get_marker")
    get_marker :: proc(ctx: ^context_) -> cstring ---

    @(link_name = "mtmd_bitmap_init")
    bitmap_init :: proc(nx: u32, ny: u32, data: ^u8) -> ^bitmap ---

    @(link_name = "mtmd_bitmap_init_from_audio")
    bitmap_init_from_audio :: proc(n_samples: uint, data: ^f32) -> ^bitmap ---

    @(link_name = "mtmd_bitmap_get_nx")
    bitmap_get_nx :: proc(bitmap_p: ^bitmap) -> u32 ---

    @(link_name = "mtmd_bitmap_get_ny")
    bitmap_get_ny :: proc(bitmap_p: ^bitmap) -> u32 ---

    @(link_name = "mtmd_bitmap_get_data")
    bitmap_get_data :: proc(bitmap_p: ^bitmap) -> ^u8 ---

    @(link_name = "mtmd_bitmap_get_n_bytes")
    bitmap_get_n_bytes :: proc(bitmap_p: ^bitmap) -> uint ---

    @(link_name = "mtmd_bitmap_is_audio")
    bitmap_is_audio :: proc(bitmap_p: ^bitmap) -> b8 ---

    @(link_name = "mtmd_bitmap_is_voice")
    bitmap_is_voice :: proc(bitmap_p: ^bitmap) -> b8 ---

    @(link_name = "mtmd_bitmap_free")
    bitmap_free :: proc(bitmap_p: ^bitmap) ---

    @(link_name = "mtmd_bitmap_get_id")
    bitmap_get_id :: proc(bitmap_p: ^bitmap) -> cstring ---

    @(link_name = "mtmd_bitmap_set_id")
    bitmap_set_id :: proc(bitmap_p: ^bitmap, id: cstring) ---

    @(link_name = "mtmd_bitmap_set_mergeable")
    bitmap_set_mergeable :: proc(bitmap_p: ^bitmap, mergeable: b8) ---

    @(link_name = "mtmd_bitmap_set_is_video")
    bitmap_set_is_video :: proc(bitmap_p: ^bitmap, is_video: b8) ---

    @(link_name = "mtmd_bitmap_set_transcript")
    bitmap_set_transcript :: proc(bitmap_p: ^bitmap, transcript: cstring) ---

    @(link_name = "mtmd_bitmap_init_lazy")
    bitmap_init_lazy :: proc(ctx: ^context_, id: cstring, user_data: rawptr, callback: bitmap_lazy_callback) -> ^bitmap ---

    @(link_name = "mtmd_input_chunks_init")
    input_chunks_init :: proc() -> ^input_chunks ---

    @(link_name = "mtmd_input_chunks_size")
    input_chunks_size :: proc(chunks: [^]input_chunks) -> uint ---

    @(link_name = "mtmd_input_chunks_get")
    input_chunks_get :: proc(chunks: [^]input_chunks, idx: uint) -> ^input_chunk ---

    @(link_name = "mtmd_input_chunks_free")
    input_chunks_free :: proc(chunks: [^]input_chunks) ---

    @(link_name = "mtmd_input_chunk_get_type")
    input_chunk_get_type :: proc(chunk: ^input_chunk) -> input_chunk_type ---

    @(link_name = "mtmd_input_chunk_get_tokens_text")
    input_chunk_get_tokens_text :: proc(chunk: ^input_chunk, n_tokens_output: ^uint) -> ^llama.token ---

    @(link_name = "mtmd_input_chunk_get_tokens_image")
    input_chunk_get_tokens_image :: proc(chunk: ^input_chunk) -> ^image_tokens ---

    @(link_name = "mtmd_input_chunk_get_n_tokens")
    input_chunk_get_n_tokens :: proc(chunk: ^input_chunk) -> uint ---

    @(link_name = "mtmd_input_chunk_get_id")
    input_chunk_get_id :: proc(chunk: ^input_chunk) -> cstring ---

    @(link_name = "mtmd_input_chunk_get_n_pos")
    input_chunk_get_n_pos :: proc(chunk: ^input_chunk) -> llama.pos ---

    @(link_name = "mtmd_input_chunk_copy")
    input_chunk_copy :: proc(chunk: ^input_chunk) -> ^input_chunk ---

    @(link_name = "mtmd_input_chunk_free")
    input_chunk_free :: proc(chunk: ^input_chunk) ---

    @(link_name = "mtmd_input_chunk_get_placeholder")
    input_chunk_get_placeholder :: proc(chunk: ^input_chunk) -> ^input_chunk ---

    @(link_name = "mtmd_input_chunk_save")
    input_chunk_save :: proc(chunk: ^input_chunk, out_buf: cstring, out_len: uint, expected_out_len: ^uint) -> i32 ---

    @(link_name = "mtmd_input_chunk_load")
    input_chunk_load :: proc(buf: cstring, len: uint) -> ^input_chunk ---

    @(link_name = "mtmd_image_tokens_get_n_tokens")
    image_tokens_get_n_tokens :: proc(image_tokens_p: ^image_tokens) -> uint ---

    @(link_name = "mtmd_image_tokens_get_id")
    image_tokens_get_id :: proc(image_tokens_p: ^image_tokens) -> cstring ---

    @(link_name = "mtmd_image_tokens_get_n_pos")
    image_tokens_get_n_pos :: proc(image_tokens_p: ^image_tokens) -> llama.pos ---

    @(link_name = "mtmd_image_tokens_get_nx")
    image_tokens_get_nx :: proc(image_tokens_p: ^image_tokens) -> uint ---

    @(link_name = "mtmd_image_tokens_get_ny")
    image_tokens_get_ny :: proc(image_tokens_p: ^image_tokens) -> uint ---

    @(link_name = "mtmd_image_tokens_get_decoder_pos")
    image_tokens_get_decoder_pos :: proc(image_tokens_p: ^image_tokens, pos_0: llama.pos, i: uint) -> decoder_pos ---

    @(link_name = "mtmd_tokenize")
    tokenize :: proc(ctx: ^context_, output: ^input_chunks, text: ^input_text, bitmaps: [^]^bitmap, n_bitmaps: uint) -> i32 ---

    @(link_name = "mtmd_tokenize_from_parts")
    tokenize_from_parts :: proc(ctx: ^context_, output: ^input_chunks, parts: [^]^input_part, n_parts: uint, add_special: b8) -> i32 ---

    @(link_name = "mtmd_encode")
    encode :: proc(ctx: ^context_, image_tokens_p: ^image_tokens) -> i32 ---

    @(link_name = "mtmd_encode_chunk")
    encode_chunk :: proc(ctx: ^context_, chunk: ^input_chunk) -> i32 ---

    @(link_name = "mtmd_get_output_embd")
    get_output_embd :: proc(ctx: ^context_) -> ^f32 ---

    @(link_name = "mtmd_batch_init")
    batch_init :: proc(ctx: ^context_) -> ^batch ---

    @(link_name = "mtmd_batch_free")
    batch_free :: proc(batch_p: ^batch) ---

    @(link_name = "mtmd_batch_add_chunk")
    batch_add_chunk :: proc(batch_p: ^batch, chunk: ^input_chunk) -> i32 ---

    @(link_name = "mtmd_batch_encode")
    batch_encode :: proc(batch_p: ^batch) -> i32 ---

    @(link_name = "mtmd_batch_get_output_embd")
    batch_get_output_embd :: proc(batch_p: ^batch, chunk: ^input_chunk) -> ^f32 ---

    @(link_name = "mtmd_log_set")
    log_set :: proc(log_callback: ggml.log_callback, user_data: rawptr) ---

    @(link_name = "mtmd_get_cap_from_file")
    get_cap_from_file :: proc(mmproj_fname: cstring) -> caps ---

    @(link_name = "mtmd_support_audio_stream")
    support_audio_stream :: proc(ctx: ^context_) -> b8 ---

    @(link_name = "mtmd_audio_stream_params_default")
    audio_stream_params_default :: proc() -> audio_stream_params ---

    @(link_name = "mtmd_audio_stream_init")
    audio_stream_init :: proc(ctx: ^context_, params: audio_stream_params) -> ^audio_stream ---

    @(link_name = "mtmd_audio_stream_free")
    audio_stream_free :: proc(stream: ^audio_stream) ---

    @(link_name = "mtmd_audio_stream_push")
    audio_stream_push :: proc(stream: ^audio_stream, samples: [^]f32, n_samples: uint) -> i32 ---

    @(link_name = "mtmd_audio_stream_flush")
    audio_stream_flush :: proc(stream: ^audio_stream, end: b8) -> i32 ---

    @(link_name = "mtmd_audio_stream_step")
    audio_stream_step :: proc(stream: ^audio_stream, last_token: llama.token) -> i32 ---

    @(link_name = "mtmd_audio_stream_get_output_embd")
    audio_stream_get_output_embd :: proc(stream: ^audio_stream) -> ^f32 ---

    @(link_name = "mtmd_audio_stream_is_seq_start")
    audio_stream_is_seq_start :: proc(stream: ^audio_stream) -> b8 ---

    @(link_name = "mtmd_audio_stream_get_n_rows")
    audio_stream_get_n_rows :: proc(stream: ^audio_stream) -> i64 ---

    @(link_name = "mtmd_audio_stream_get_n_rows_flushed")
    audio_stream_get_n_rows_flushed :: proc(stream: ^audio_stream) -> i64 ---

    @(link_name = "mtmd_gen_audio_get_info")
    gen_audio_get_info :: proc(ctx: ^context_) -> gen_audio_info ---

    @(link_name = "mtmd_gen_audio_read_tensor")
    gen_audio_read_tensor :: proc(ctx: ^context_, name: cstring, out: ^f32, n_max: uint) -> uint ---

    @(link_name = "mtmd_gen_audio_voice_name")
    gen_audio_voice_name :: proc(ctx: ^context_, idx: i32) -> cstring ---

    @(link_name = "mtmd_gen_audio_g2p")
    gen_audio_g2p :: proc(ctx: ^context_, word: cstring, buf: cstring, buf_size: uint) -> i32 ---

    @(link_name = "mtmd_gen_audio_get_voice")
    gen_audio_get_voice :: proc(ctx: ^context_, name: cstring) -> ^bitmap ---

    @(link_name = "mtmd_gen_state_params_default")
    gen_state_params_default :: proc() -> gen_state_params ---

    @(link_name = "mtmd_gen_state_init")
    gen_state_init :: proc(ctx: ^context_, params: gen_state_params) -> ^gen_state ---

    @(link_name = "mtmd_gen_state_free")
    gen_state_free :: proc(state: ^gen_state) ---

    @(link_name = "mtmd_gen_state_reset")
    gen_state_reset :: proc(state: ^gen_state) ---

    @(link_name = "mtmd_gen_state_set_ref")
    gen_state_set_ref :: proc(ctx: ^context_, state: ^gen_state) -> i32 ---

    @(link_name = "mtmd_gen_state_get_ref_codes")
    gen_state_get_ref_codes :: proc(state: ^gen_state, n_codes: [^]uint) -> ^i32 ---

    @(link_name = "mtmd_gen_inp_default")
    gen_inp_default :: proc(ctx: ^context_) -> gen_inp ---

    @(link_name = "mtmd_gen_audio_process")
    gen_audio_process :: proc(ctx: ^context_, state: ^gen_state, inp: ^gen_inp, out: ^gen_out) -> i32 ---

    @(link_name = "mtmd_test_create_input_chunks")
    test_create_input_chunks :: proc() -> ^input_chunks ---

    @(link_name = "mtmd_helper_video_init_params_default")
    helper_video_init_params_default :: proc() -> helper_video_init_params ---

    @(link_name = "mtmd_helper_init_opt_default")
    helper_init_opt_default :: proc() -> helper_init_opt ---

    @(link_name = "mtmd_helper_log_set")
    helper_log_set :: proc(log_callback: ggml.log_callback, user_data: rawptr) ---

    @(link_name = "mtmd_helper_bitmap_init_from_file")
    helper_bitmap_init_from_file :: proc(ctx: ^context_, fname: cstring, placeholder: b8, opt: helper_init_opt) -> helper_bitmap_wrapper ---

    @(link_name = "mtmd_helper_bitmap_init_from_buf")
    helper_bitmap_init_from_buf :: proc(ctx: ^context_, buf: ^u8, len: uint, placeholder: b8, opt: helper_init_opt) -> helper_bitmap_wrapper ---

    @(link_name = "mtmd_helper_get_media_meta")
    helper_get_media_meta :: proc(buf: ^u8, len: uint, opt: helper_init_opt, out: ^helper_media_meta) -> i32 ---

    @(link_name = "mtmd_helper_resampler_init")
    helper_resampler_init :: proc(rate_in: i32, rate_out: i32) -> ^helper_resampler ---

    @(link_name = "mtmd_helper_resampler_free")
    helper_resampler_free :: proc(ctx: ^helper_resampler) ---

    @(link_name = "mtmd_helper_resampler_process")
    helper_resampler_process :: proc(ctx: ^helper_resampler, in_p: ^f32, n_in: uint, out: ^^f32) -> i64 ---

    @(link_name = "mtmd_helper_get_n_tokens")
    helper_get_n_tokens :: proc(chunks: [^]input_chunks) -> uint ---

    @(link_name = "mtmd_helper_get_n_pos")
    helper_get_n_pos :: proc(chunks: [^]input_chunks) -> llama.pos ---

    @(link_name = "mtmd_helper_image_get_decoder_pos")
    helper_image_get_decoder_pos :: proc(image: ^image_tokens, pos_0: llama.pos, out_pos: [^]decoder_pos) ---

    @(link_name = "mtmd_helper_eval_chunks")
    helper_eval_chunks :: proc(ctx: ^context_, lctx: ^llama.context_, chunks: [^]input_chunks, n_past: llama.pos, seq_id: llama.seq_id, n_batch: i32, logits_last: b8, new_n_past: ^llama.pos) -> i32 ---

    @(link_name = "mtmd_helper_eval_chunk_single")
    helper_eval_chunk_single :: proc(ctx: ^context_, lctx: ^llama.context_, chunk: ^input_chunk, n_past: llama.pos, seq_id: llama.seq_id, n_batch: i32, logits_last: b8, new_n_past: ^llama.pos) -> i32 ---

    @(link_name = "mtmd_helper_decode_image_chunk")
    helper_decode_image_chunk :: proc(ctx: ^context_, lctx: ^llama.context_, chunk: ^input_chunk, encoded_embd: ^f32, n_past: llama.pos, seq_id: llama.seq_id, n_batch: i32, new_n_past: ^llama.pos, callback: helper_post_decode_callback, user_data: rawptr) -> i32 ---

    @(link_name = "mtmd_helper_video_init")
    helper_video_init :: proc(mctx: ^context_, path: cstring, params: helper_video_init_params) -> ^helper_video ---

    @(link_name = "mtmd_helper_video_init_from_buf")
    helper_video_init_from_buf :: proc(mctx: ^context_, buf: ^u8, len: uint, params: helper_video_init_params) -> ^helper_video ---

    @(link_name = "mtmd_helper_video_free")
    helper_video_free :: proc(ctx: ^helper_video) ---

    @(link_name = "mtmd_helper_video_get_info")
    helper_video_get_info :: proc(ctx: ^helper_video) -> helper_video_info ---

    @(link_name = "mtmd_helper_video_read_next")
    helper_video_read_next :: proc(ctx: ^helper_video, out_bitmap: ^^bitmap, out_text: ^cstring) -> i32 ---

    @(link_name = "mtmd_helper_get_capabilities")
    helper_get_capabilities :: proc(model: ^llama.model, mctx: ^context_) -> helper_cap ---

    @(link_name = "mtmd_helper_model_can_chat")
    helper_model_can_chat :: proc(lctx: ^llama.context_, mctx: ^context_) -> b8 ---

    @(link_name = "mtmd_helper_support_video")
    helper_support_video :: proc(ctx: ^context_) -> b8 ---

    @(link_name = "mtmd_helper_gen_audio_inp_default")
    helper_gen_audio_inp_default :: proc() -> helper_gen_audio_inp ---

    @(link_name = "mtmd_helper_gen_audio_init")
    helper_gen_audio_init :: proc(lctx: ^llama.context_, mctx: ^context_) -> ^helper_gen_audio ---

    @(link_name = "mtmd_helper_gen_audio_free")
    helper_gen_audio_free :: proc(ctx: ^helper_gen_audio) ---

    @(link_name = "mtmd_helper_gen_audio_reset")
    helper_gen_audio_reset :: proc(ctx: ^helper_gen_audio) ---

    @(link_name = "mtmd_helper_gen_audio_max_frames")
    helper_gen_audio_max_frames :: proc(ctx: ^helper_gen_audio) -> i32 ---

    @(link_name = "mtmd_helper_gen_audio_set_input")
    helper_gen_audio_set_input :: proc(ctx: ^helper_gen_audio, inp: ^helper_gen_audio_inp) -> i32 ---

    @(link_name = "mtmd_helper_gen_audio_step_prompt")
    helper_gen_audio_step_prompt :: proc(ctx: ^helper_gen_audio, n_batch: i32) -> i32 ---

    @(link_name = "mtmd_helper_gen_audio_step_gen")
    helper_gen_audio_step_gen :: proc(ctx: ^helper_gen_audio, sampled: llama.token, h_state_in: ^f32, h_state_out: ^^f32, out_stop: ^b8) -> i32 ---

    @(link_name = "mtmd_helper_gen_audio_next_is_text")
    helper_gen_audio_next_is_text :: proc(ctx: ^helper_gen_audio) -> b8 ---

    @(link_name = "mtmd_helper_gen_audio_get_logit_bias")
    helper_gen_audio_get_logit_bias :: proc(ctx: ^helper_gen_audio, n_bias: [^]uint) -> ^llama.logit_bias ---

    @(link_name = "mtmd_helper_audio_stream_get_logit_bias")
    helper_audio_stream_get_logit_bias :: proc(mctx: ^context_, model: ^llama.model, out: ^llama.logit_bias, n_max: i32) -> i32 ---

    @(link_name = "mtmd_helper_gen_audio_get_output")
    helper_gen_audio_get_output :: proc(ctx: ^helper_gen_audio, out_sample_rate: ^i32, out_data: ^cstring, out_data_len: ^uint, out_n_samples: [^]i64) -> i32 ---

    @(link_name = "mtmd_helper_gen_audio_flush")
    helper_gen_audio_flush :: proc(ctx: ^helper_gen_audio) -> i32 ---

}

when (ODIN_OS == .Linux) {

when (ODIN_OS == .Linux) {
    foreign import mtmd_runic { "../common_libs/linux/libggml.a", "system:stdc++", "system:vulkan", "system:gomp", "../common_libs/linux/libggml-base.a", "../common_libs/linux/libggml-cpu.a", "../common_libs/linux/libggml-vulkan.a", "../common_libs/linux/libllama.a", "../common_libs/linux/libllama-common.a", "../common_libs/linux/libmtmd.a" }
} 

}

when (ODIN_OS == .Windows) {

when (ODIN_OS == .Windows) {
    foreign import mtmd_runic { "../common_libs/windows/ggml.lib", "system:ucrt.lib", "system:advapi32.lib", "system:vulkan-1.lib", "../common_libs/windows/ggml-base.lib", "../common_libs/windows/ggml-cpu.lib", "../common_libs/windows/ggml-vulkan.lib", "../common_libs/windows/llama.lib", "../common_libs/windows/llama-common.lib", "../common_libs/windows/mtmd.lib" }
} 

}

