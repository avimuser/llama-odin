#+build linux amd64, windows amd64
package llama

import "../ggml"

DEFAULT_SEED :: 4294967295
TOKEN_NULL :: -1
FILE_MAGIC_GGLA :: `0x67676c61u`
FILE_MAGIC_GGSN :: `0x6767736eu`
FILE_MAGIC_GGSQ :: `0x67677371u`
SESSION_MAGIC :: `0x6767736eu`
SESSION_VERSION :: 11
STATE_SEQ_MAGIC :: `0x67677371u`
STATE_SEQ_VERSION :: 4
STATE_SEQ_FLAGS_NONE :: 0
STATE_SEQ_FLAGS_SWA_ONLY :: 1
STATE_SEQ_FLAGS_PARTIAL_ONLY :: 1
STATE_SEQ_FLAGS_ON_DEVICE :: 2
DRY_MAX_SEQ_BREAKERS :: 64

memory_i :: struct #packed {}
memory_t :: ^memory_i
pos :: i32
token :: i32
seq_id :: i32
vocab_type :: enum u32 {VOCAB_TYPE_NONE = 0, VOCAB_TYPE_SPM = 1, VOCAB_TYPE_BPE = 2, VOCAB_TYPE_WPM = 3, VOCAB_TYPE_UGM = 4, VOCAB_TYPE_RWKV = 5, VOCAB_TYPE_PLAMO2 = 6, VOCAB_TYPE_TEST = 7, VOCAB_TYPE_PLAMO3 = 8 }
rope_type :: enum i32 {ROPE_TYPE_NONE = -1, ROPE_TYPE_NORM = 0, ROPE_TYPE_NEOX = 2, ROPE_TYPE_MROPE = 8, ROPE_TYPE_IMROPE = 40, ROPE_TYPE_VISION = 24 }
token_type :: enum u32 {TOKEN_TYPE_UNDEFINED = 0, TOKEN_TYPE_NORMAL = 1, TOKEN_TYPE_UNKNOWN = 2, TOKEN_TYPE_CONTROL = 3, TOKEN_TYPE_USER_DEFINED = 4, TOKEN_TYPE_UNUSED = 5, TOKEN_TYPE_BYTE = 6 }
token_attr :: enum u32 {TOKEN_ATTR_UNDEFINED = 0, TOKEN_ATTR_UNKNOWN = 1, TOKEN_ATTR_UNUSED = 2, TOKEN_ATTR_NORMAL = 4, TOKEN_ATTR_CONTROL = 8, TOKEN_ATTR_USER_DEFINED = 16, TOKEN_ATTR_BYTE = 32, TOKEN_ATTR_NORMALIZED = 64, TOKEN_ATTR_LSTRIP = 128, TOKEN_ATTR_RSTRIP = 256, TOKEN_ATTR_SINGLE_WORD = 512 }
ftype :: enum u32 {FTYPE_ALL_F32 = 0, FTYPE_MOSTLY_F16 = 1, FTYPE_MOSTLY_Q4_0 = 2, FTYPE_MOSTLY_Q4_1 = 3, FTYPE_MOSTLY_Q8_0 = 7, FTYPE_MOSTLY_Q5_0 = 8, FTYPE_MOSTLY_Q5_1 = 9, FTYPE_MOSTLY_Q2_K = 10, FTYPE_MOSTLY_Q3_K_S = 11, FTYPE_MOSTLY_Q3_K_M = 12, FTYPE_MOSTLY_Q3_K_L = 13, FTYPE_MOSTLY_Q4_K_S = 14, FTYPE_MOSTLY_Q4_K_M = 15, FTYPE_MOSTLY_Q5_K_S = 16, FTYPE_MOSTLY_Q5_K_M = 17, FTYPE_MOSTLY_Q6_K = 18, FTYPE_MOSTLY_IQ2_XXS = 19, FTYPE_MOSTLY_IQ2_XS = 20, FTYPE_MOSTLY_Q2_K_S = 21, FTYPE_MOSTLY_IQ3_XS = 22, FTYPE_MOSTLY_IQ3_XXS = 23, FTYPE_MOSTLY_IQ1_S = 24, FTYPE_MOSTLY_IQ4_NL = 25, FTYPE_MOSTLY_IQ3_S = 26, FTYPE_MOSTLY_IQ3_M = 27, FTYPE_MOSTLY_IQ2_S = 28, FTYPE_MOSTLY_IQ2_M = 29, FTYPE_MOSTLY_IQ4_XS = 30, FTYPE_MOSTLY_IQ1_M = 31, FTYPE_MOSTLY_BF16 = 32, FTYPE_MOSTLY_TQ1_0 = 36, FTYPE_MOSTLY_TQ2_0 = 37, FTYPE_MOSTLY_MXFP4_MOE = 38, FTYPE_MOSTLY_NVFP4 = 39, FTYPE_MOSTLY_Q1_0 = 40, FTYPE_MOSTLY_Q2_0 = 41, FTYPE_MOSTLY_F8_E4M3 = 42, FTYPE_GUESSED = 1024 }
rope_scaling_type :: enum i32 {ROPE_SCALING_TYPE_UNSPECIFIED = -1, ROPE_SCALING_TYPE_NONE = 0, ROPE_SCALING_TYPE_LINEAR = 1, ROPE_SCALING_TYPE_YARN = 2, ROPE_SCALING_TYPE_LONGROPE = 3, ROPE_SCALING_TYPE_MAX_VALUE = 3 }
pooling_type :: enum i32 {POOLING_TYPE_UNSPECIFIED = -1, POOLING_TYPE_NONE = 0, POOLING_TYPE_MEAN = 1, POOLING_TYPE_CLS = 2, POOLING_TYPE_LAST = 3, POOLING_TYPE_RANK = 4 }
attention_type :: enum i32 {ATTENTION_TYPE_UNSPECIFIED = -1, ATTENTION_TYPE_CAUSAL = 0, ATTENTION_TYPE_NON_CAUSAL = 1 }
flash_attn_type :: enum i32 {FLASH_ATTN_TYPE_AUTO = -1, FLASH_ATTN_TYPE_DISABLED = 0, FLASH_ATTN_TYPE_ENABLED = 1 }
split_mode :: enum u32 {SPLIT_MODE_NONE = 0, SPLIT_MODE_LAYER = 1, SPLIT_MODE_ROW = 2, SPLIT_MODE_TENSOR = 3 }
load_mode :: enum i32 {LOAD_MODE_AUTO = -1, LOAD_MODE_NONE = 0, LOAD_MODE_MMAP = 1, LOAD_MODE_MLOCK = 2, LOAD_MODE_MMAP_MLOCK = 3, LOAD_MODE_DIRECT_IO = 4 }
lazy_mode :: enum u32 {LAZY_MODE_OFF = 0, LAZY_MODE_AUTO = 1, LAZY_MODE_ON = 2 }
context_type :: enum u32 {CONTEXT_TYPE_DEFAULT = 0, CONTEXT_TYPE_MTP = 1 }
dflash_variant :: enum i32 {DFLASH_VARIANT_NONE = -1, DFLASH_VARIANT_DFLASH = 0, DFLASH_VARIANT_DFLASH2 = 1, DFLASH_VARIANT_DSPARK = 2, DFLASH_VARIANT_LILICORR = 3 }
token_data :: struct {
    id: token,
    logit: f32,
    p: f32,
}
token_data_array :: struct {
    data: ^token_data,
    size: uint,
    selected: i64,
    sorted: b8,
}
progress_callback :: #type proc "c" (progress: f32, user_data: rawptr) -> b8
batch :: struct {
    n_tokens: i32,
    token_m: ^token,
    embd_m: ^f32,
    pos_m: ^pos,
    n_seq_id: ^i32,
    seq_id_m: ^^seq_id,
    logits: [^]i8,
}
model_kv_override_type :: enum u32 {KV_OVERRIDE_TYPE_INT = 0, KV_OVERRIDE_TYPE_FLOAT = 1, KV_OVERRIDE_TYPE_BOOL = 2, KV_OVERRIDE_TYPE_STR = 3 }
model_meta_key :: enum u32 {MODEL_META_KEY_SAMPLING_SEQUENCE = 0, MODEL_META_KEY_SAMPLING_TOP_K = 1, MODEL_META_KEY_SAMPLING_TOP_P = 2, MODEL_META_KEY_SAMPLING_MIN_P = 3, MODEL_META_KEY_SAMPLING_XTC_PROBABILITY = 4, MODEL_META_KEY_SAMPLING_XTC_THRESHOLD = 5, MODEL_META_KEY_SAMPLING_TEMP = 6, MODEL_META_KEY_SAMPLING_PENALTY_LAST_N = 7, MODEL_META_KEY_SAMPLING_PENALTY_REPEAT = 8, MODEL_META_KEY_SAMPLING_MIROSTAT = 9, MODEL_META_KEY_SAMPLING_MIROSTAT_TAU = 10, MODEL_META_KEY_SAMPLING_MIROSTAT_ETA = 11 }
process_type :: enum u32 {PROCESS_TYPE_ENCODE = 0, PROCESS_TYPE_DECODE = 1 }
model_kv_override :: struct {
    tag: model_kv_override_type,
    key: [128]i8,
}
backend_buffer_type :: rawptr
backend_buffer_type_t :: ^backend_buffer_type
model_tensor_buft_override :: struct {
    pattern: cstring,
    buft: backend_buffer_type_t,
}
backend_device :: rawptr
backend_dev_t :: ^backend_device
model_params :: struct {
    devices: [^]backend_dev_t,
    tensor_buft_overrides: [^]model_tensor_buft_override,
    n_gpu_layers: i32,
    split_mode_m: split_mode,
    load_mode_m: load_mode,
    lazy_mode_m: lazy_mode,
    main_gpu: i32,
    tensor_split: ^f32,
    progress_callback_m: progress_callback,
    progress_callback_user_data: rawptr,
    kv_overrides: [^]model_kv_override,
    vocab_only: b8,
    check_tensors: b8,
    use_extra_bufts: b8,
    no_host: b8,
    no_alloc: b8,
    load_mtp: b8,
}
sampler_context_t :: rawptr
sampler :: struct {
    iface: ^sampler_i,
    ctx: sampler_context_t,
}
sampler_seq_config :: struct {
    seq_id_m: seq_id,
    sampler_m: ^sampler,
}
backend_sched_eval_callback :: #type proc "c" (t: ^ggml.tensor, ask: b8, user_data: rawptr) -> b8
context_ :: struct #packed {}
context_params :: struct {
    n_ctx: u32,
    n_batch: u32,
    n_ubatch: u32,
    n_seq_max: u32,
    n_rs_seq: u32,
    n_outputs_max: u32,
    n_outputs_max_per_seq: u32,
    n_threads: i32,
    n_threads_batch: i32,
    ctx_type: context_type,
    rope_scaling_type_m: rope_scaling_type,
    pooling_type_m: pooling_type,
    attention_type_m: attention_type,
    flash_attn_type_m: flash_attn_type,
    rope_freq_base: f32,
    rope_freq_scale: f32,
    yarn_ext_factor: f32,
    yarn_attn_factor: f32,
    yarn_beta_fast: f32,
    yarn_beta_slow: f32,
    yarn_orig_ctx: u32,
    cb_eval: backend_sched_eval_callback,
    cb_eval_user_data: rawptr,
    type_k: ggml.type,
    type_v: ggml.type,
    moe_cache_size: uint,
    moe_cache_cpu_share: f32,
    abort_callback: ggml.abort_callback,
    abort_callback_data: rawptr,
    embeddings: b8,
    offload_kqv: b8,
    no_perf: b8,
    op_offload: b8,
    swa_full: b8,
    kv_unified: b8,
    samplers: [^]sampler_seq_config,
    n_samplers: uint,
    ctx_other: ^context_,
}
model_tensor_override :: struct {
    pattern: cstring,
    type: ggml.type,
}
model_imatrix_data :: struct {
    name: cstring,
    data: ^f32,
    size: uint,
}
model_quantize_params :: struct {
    nthread: i32,
    ftype_m: ftype,
    output_tensor_type: ggml.type,
    token_embedding_type: ggml.type,
    allow_requantize: b8,
    quantize_output_tensor: b8,
    only_copy: b8,
    pure: b8,
    keep_split: b8,
    dry_run: b8,
    imatrix: ^model_imatrix_data,
    kv_overrides: [^]model_kv_override,
    tt_overrides: [^]model_tensor_override,
    prune_layers: [^]i32,
    max_buf_size: uint,
    activations: [^]model_imatrix_data,
    statistics: [^]model_imatrix_data,
    stats_schema: ^cstring,
    target_bpw: f32,
    target_size: i64,
    state_file: cstring,
    target_exclude: ^ggml.type,
    abort_callback: ggml.abort_callback,
    abort_callback_data: rawptr,
}
logit_bias :: struct {
    token_m: token,
    bias: f32,
}
sampler_chain_params :: struct {
    no_perf: b8,
}
chat_message :: struct {
    role: cstring,
    content: cstring,
}
model_set_tensor_data_t :: #type proc "c" (tensor: ^ggml.tensor, userdata: rawptr)
state_seq_flags :: u32
embd :: struct {
    data: ^f32,
    n_rows: uint,
    n_embd: uint,
}
sampler_data :: struct {
    logits: [^]ggml.tensor,
    probs: [^]ggml.tensor,
    sampled: ^ggml.tensor,
    candidates: [^]ggml.tensor,
}
name_func_ptr_anon_0 :: #type proc "c" (smpl: ^sampler) -> cstring
accept_func_ptr_anon_1 :: #type proc "c" (smpl: ^sampler, token_p: token)
apply_func_ptr_anon_2 :: #type proc "c" (smpl: ^sampler, cur_p: ^token_data_array)
reset_func_ptr_anon_3 :: #type proc "c" (smpl: ^sampler)
clone_func_ptr_anon_4 :: #type proc "c" (smpl: ^sampler) -> ^sampler
free_func_ptr_anon_5 :: #type proc "c" (smpl: ^sampler)
backend_init_func_ptr_anon_6 :: #type proc "c" (smpl: ^sampler, buft: backend_buffer_type_t, n_outputs_max_per_seq: u32) -> b8
backend_accept_func_ptr_anon_7 :: #type proc "c" (smpl: ^sampler, ctx: ^ggml.context_, gf: ^ggml.cgraph, selected_token: ^ggml.tensor)
backend_apply_func_ptr_anon_8 :: #type proc "c" (smpl: ^sampler, ctx: ^ggml.context_, gf: ^ggml.cgraph, data: ^sampler_data)
backend_set_input_func_ptr_anon_9 :: #type proc "c" (smpl: ^sampler)
backend_reset_func_ptr_anon_10 :: #type proc "c" (smpl: ^sampler)
copy_state_func_ptr_anon_11 :: #type proc "c" (src: ^sampler, dst: ^sampler)
sampler_i :: struct {
    name: name_func_ptr_anon_0,
    accept: accept_func_ptr_anon_1,
    apply: apply_func_ptr_anon_2,
    reset: reset_func_ptr_anon_3,
    clone: clone_func_ptr_anon_4,
    free: free_func_ptr_anon_5,
    backend_init: backend_init_func_ptr_anon_6,
    backend_accept: backend_accept_func_ptr_anon_7,
    backend_apply: backend_apply_func_ptr_anon_8,
    backend_set_input: backend_set_input_func_ptr_anon_9,
    backend_reset: backend_reset_func_ptr_anon_10,
    copy_state: copy_state_func_ptr_anon_11,
}
perf_context_data :: struct {
    t_start_ms: f64,
    t_load_ms: f64,
    t_p_eval_ms: f64,
    t_eval_ms: f64,
    n_p_eval: i32,
    n_eval: i32,
    n_reused: i32,
    n_reallocs_same: i32,
    n_reallocs_diff: i32,
}
perf_sampler_data :: struct {
    t_sample_ms: f64,
    n_sample: i32,
}
opt_param_filter :: #type proc "c" (tensor: ^ggml.tensor, userdata: rawptr) -> b8
adamw_struct_anon_12 :: struct {
    alpha: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    wd: f32,
}
sgd_struct_anon_13 :: struct {
    alpha: f32,
    wd: f32,
}
opt_optimizer_params :: struct {
    adamw: adamw_struct_anon_12,
    sgd: sgd_struct_anon_13,
}
opt_get_optimizer_params :: #type proc "c" (userdata: rawptr) -> opt_optimizer_params
opt_optimizer_type :: enum u32 {OPT_OPTIMIZER_TYPE_ADAMW = 0, OPT_OPTIMIZER_TYPE_SGD = 1, OPT_OPTIMIZER_TYPE_COUNT = 2 }
opt_params :: struct {
    n_ctx_train: u32,
    param_filter: opt_param_filter,
    param_filter_ud: rawptr,
    get_opt_pars: opt_get_optimizer_params,
    get_opt_pars_ud: rawptr,
    optimizer_type: opt_optimizer_type,
}
vocab :: struct #packed {}
model :: struct #packed {}
adapter_lora :: struct #packed {}
batch_ext :: struct #packed {}
numa_strategy :: enum u32 {NUMA_STRATEGY_DISABLED = 0, NUMA_STRATEGY_DISTRIBUTE = 1, NUMA_STRATEGY_ISOLATE = 2, NUMA_STRATEGY_NUMACTL = 3, NUMA_STRATEGY_MIRROR = 4, NUMA_STRATEGY_COUNT = 5 }
opt_dataset :: rawptr
opt_dataset_t :: ^opt_dataset
opt_result :: rawptr
opt_result_t :: ^opt_result
opt_context :: rawptr
opt_context_t :: ^opt_context
opt_epoch_callback :: #type proc "c" (train: b8, opt_ctx: opt_context_t, dataset: opt_dataset_t, result: opt_result_t, ibatch: i64, ibatch_max: i64, t_start_us: i64)

@(default_calling_convention = "c")
foreign llama_runic {
    @(link_name = "llama_ftype_name")
    ftype_name :: proc(ftype_p: ftype) -> cstring ---

    @(link_name = "llama_flash_attn_type_name")
    flash_attn_type_name :: proc(flash_attn_type_p: flash_attn_type) -> cstring ---

    @(link_name = "llama_load_mode_name")
    load_mode_name :: proc(load_mode_p: load_mode) -> cstring ---

    @(link_name = "llama_load_mode_from_str")
    load_mode_from_str :: proc(str: cstring) -> load_mode ---

    @(link_name = "llama_version")
    version :: proc() -> cstring ---

    @(link_name = "llama_model_default_params")
    model_default_params :: proc() -> model_params ---

    @(link_name = "llama_context_default_params")
    context_default_params :: proc() -> context_params ---

    @(link_name = "llama_sampler_chain_default_params")
    sampler_chain_default_params :: proc() -> sampler_chain_params ---

    @(link_name = "llama_model_quantize_default_params")
    model_quantize_default_params :: proc() -> model_quantize_params ---

    @(link_name = "llama_backend_init")
    backend_init :: proc() ---

    @(link_name = "llama_backend_free")
    backend_free :: proc() ---

    @(link_name = "llama_numa_init")
    numa_init :: proc(numa: numa_strategy) ---

    @(link_name = "llama_attach_threadpool")
    attach_threadpool :: proc(ctx: ^context_, threadpool: ggml.threadpool_t, threadpool_batch: ggml.threadpool_t) ---

    @(link_name = "llama_detach_threadpool")
    detach_threadpool :: proc(ctx: ^context_) ---

    @(link_name = "llama_model_init_from_user")
    model_init_from_user :: proc(metadata: ^ggml.context_, set_tensor_data: model_set_tensor_data_t, set_tensor_data_ud: rawptr, params: model_params) -> ^model ---

    @(link_name = "llama_model_load_from_file")
    model_load_from_file :: proc(path_model: cstring, params: model_params) -> ^model ---

    @(link_name = "llama_model_load_from_file_ptr")
    model_load_from_file_ptr :: proc(file: ^i32, params: model_params) -> ^model ---

    @(link_name = "llama_model_load_from_splits")
    model_load_from_splits :: proc(paths: [^]cstring, n_paths: uint, params: model_params) -> ^model ---

    @(link_name = "llama_model_save_to_file")
    model_save_to_file :: proc(model_p: ^model, path_model: cstring) ---

    @(link_name = "llama_model_free")
    model_free :: proc(model_p: ^model) ---

    @(link_name = "llama_init_from_model")
    init_from_model :: proc(model_p: ^model, params: context_params) -> ^context_ ---

    @(link_name = "llama_free")
    free :: proc(ctx: ^context_) ---

    @(link_name = "llama_time_us")
    time_us :: proc() -> i64 ---

    @(link_name = "llama_max_devices")
    max_devices :: proc() -> uint ---

    @(link_name = "llama_max_parallel_sequences")
    max_parallel_sequences :: proc() -> uint ---

    @(link_name = "llama_max_tensor_buft_overrides")
    max_tensor_buft_overrides :: proc() -> uint ---

    @(link_name = "llama_supports_mmap")
    supports_mmap :: proc() -> b8 ---

    @(link_name = "llama_supports_mlock")
    supports_mlock :: proc() -> b8 ---

    @(link_name = "llama_supports_gpu_offload")
    supports_gpu_offload :: proc() -> b8 ---

    @(link_name = "llama_supports_rpc")
    supports_rpc :: proc() -> b8 ---

    @(link_name = "llama_n_ctx")
    n_ctx :: proc(ctx: ^context_) -> u32 ---

    @(link_name = "llama_n_ctx_seq")
    n_ctx_seq :: proc(ctx: ^context_) -> u32 ---

    @(link_name = "llama_n_batch")
    n_batch :: proc(ctx: ^context_) -> u32 ---

    @(link_name = "llama_n_ubatch")
    n_ubatch :: proc(ctx: ^context_) -> u32 ---

    @(link_name = "llama_n_seq_max")
    n_seq_max :: proc(ctx: ^context_) -> u32 ---

    @(link_name = "llama_n_rs_seq")
    n_rs_seq :: proc(ctx: ^context_) -> u32 ---

    @(link_name = "llama_get_model")
    get_model :: proc(ctx: ^context_) -> ^model ---

    @(link_name = "llama_get_memory")
    get_memory :: proc(ctx: ^context_) -> memory_t ---

    @(link_name = "llama_pooling_type")
    pooling_type_f :: proc(ctx: ^context_) -> pooling_type ---

    @(link_name = "llama_model_get_vocab")
    model_get_vocab :: proc(model_p: ^model) -> ^vocab ---

    @(link_name = "llama_model_rope_type")
    model_rope_type :: proc(model_p: ^model) -> rope_type ---

    @(link_name = "llama_model_n_ctx_train")
    model_n_ctx_train :: proc(model_p: ^model) -> i32 ---

    @(link_name = "llama_model_n_embd")
    model_n_embd :: proc(model_p: ^model) -> i32 ---

    @(link_name = "llama_model_n_embd_inp")
    model_n_embd_inp :: proc(model_p: ^model) -> i32 ---

    @(link_name = "llama_model_n_embd_out")
    model_n_embd_out :: proc(model_p: ^model) -> i32 ---

    @(link_name = "llama_model_n_layer")
    model_n_layer :: proc(model_p: ^model) -> i32 ---

    @(link_name = "llama_model_n_layer_nextn")
    model_n_layer_nextn :: proc(model_p: ^model) -> i32 ---

    @(link_name = "llama_model_n_head")
    model_n_head :: proc(model_p: ^model) -> i32 ---

    @(link_name = "llama_model_n_head_kv")
    model_n_head_kv :: proc(model_p: ^model) -> i32 ---

    @(link_name = "llama_model_n_swa")
    model_n_swa :: proc(model_p: ^model) -> i32 ---

    @(link_name = "llama_model_rope_freq_scale_train")
    model_rope_freq_scale_train :: proc(model_p: ^model) -> f32 ---

    @(link_name = "llama_model_n_cls_out")
    model_n_cls_out :: proc(model_p: ^model) -> u32 ---

    @(link_name = "llama_model_cls_label")
    model_cls_label :: proc(model_p: ^model, i: u32) -> cstring ---

    @(link_name = "llama_vocab_type")
    vocab_type_f :: proc(vocab_p: ^vocab) -> vocab_type ---

    @(link_name = "llama_vocab_n_tokens")
    vocab_n_tokens :: proc(vocab_p: ^vocab) -> i32 ---

    @(link_name = "llama_model_meta_val_str")
    model_meta_val_str :: proc(model_p: ^model, key: cstring, buf: cstring, buf_size: uint) -> i32 ---

    @(link_name = "llama_model_meta_count")
    model_meta_count :: proc(model_p: ^model) -> i32 ---

    @(link_name = "llama_model_meta_key_str")
    model_meta_key_str :: proc(key: model_meta_key) -> cstring ---

    @(link_name = "llama_model_meta_key_by_index")
    model_meta_key_by_index :: proc(model_p: ^model, i: i32, buf: cstring, buf_size: uint) -> i32 ---

    @(link_name = "llama_model_meta_val_str_by_index")
    model_meta_val_str_by_index :: proc(model_p: ^model, i: i32, buf: cstring, buf_size: uint) -> i32 ---

    @(link_name = "llama_model_meta_arr_n")
    model_meta_arr_n :: proc(model_p: ^model, key: cstring) -> i32 ---

    @(link_name = "llama_model_meta_arr_str")
    model_meta_arr_str :: proc(model_p: ^model, key: cstring, i: i32) -> cstring ---

    @(link_name = "llama_model_desc")
    model_desc :: proc(model_p: ^model, buf: cstring, buf_size: uint) -> i32 ---

    @(link_name = "llama_model_ftype")
    model_ftype :: proc(model_p: ^model) -> ftype ---

    @(link_name = "llama_model_size")
    model_size :: proc(model_p: ^model) -> u64 ---

    @(link_name = "llama_model_chat_template")
    model_chat_template :: proc(model_p: ^model, name: cstring) -> cstring ---

    @(link_name = "llama_model_n_params")
    model_n_params :: proc(model_p: ^model) -> u64 ---

    @(link_name = "llama_model_has_encoder")
    model_has_encoder :: proc(model_p: ^model) -> b8 ---

    @(link_name = "llama_model_has_decoder")
    model_has_decoder :: proc(model_p: ^model) -> b8 ---

    @(link_name = "llama_model_decoder_start_token")
    model_decoder_start_token :: proc(model_p: ^model) -> token ---

    @(link_name = "llama_model_is_recurrent")
    model_is_recurrent :: proc(model_p: ^model) -> b8 ---

    @(link_name = "llama_model_is_hybrid")
    model_is_hybrid :: proc(model_p: ^model) -> b8 ---

    @(link_name = "llama_model_is_diffusion")
    model_is_diffusion :: proc(model_p: ^model) -> b8 ---

    @(link_name = "llama_model_quantize")
    model_quantize :: proc(fname_inp: cstring, fname_out: cstring, params: [^]model_quantize_params) -> u32 ---

    @(link_name = "llama_model_dflash_variant")
    model_dflash_variant :: proc(model_p: ^model) -> dflash_variant ---

    @(link_name = "llama_model_dflash_selector_top_k")
    model_dflash_selector_top_k :: proc(model_p: ^model) -> i32 ---

    @(link_name = "llama_model_target_layer_ids")
    model_target_layer_ids :: proc(model_p: ^model) -> ^i32 ---

    @(link_name = "llama_model_target_layer_ids_n")
    model_target_layer_ids_n :: proc(model_p: ^model) -> u32 ---

    @(link_name = "llama_adapter_lora_init")
    adapter_lora_init :: proc(model_p: ^model, path_lora: cstring) -> ^adapter_lora ---

    @(link_name = "llama_adapter_lora_init_from_file_ptr")
    adapter_lora_init_from_file_ptr :: proc(model_p: ^model, file: ^i32) -> ^adapter_lora ---

    @(link_name = "llama_adapter_meta_val_str")
    adapter_meta_val_str :: proc(adapter: ^adapter_lora, key: cstring, buf: cstring, buf_size: uint) -> i32 ---

    @(link_name = "llama_adapter_meta_count")
    adapter_meta_count :: proc(adapter: ^adapter_lora) -> i32 ---

    @(link_name = "llama_adapter_meta_key_by_index")
    adapter_meta_key_by_index :: proc(adapter: ^adapter_lora, i: i32, buf: cstring, buf_size: uint) -> i32 ---

    @(link_name = "llama_adapter_meta_val_str_by_index")
    adapter_meta_val_str_by_index :: proc(adapter: ^adapter_lora, i: i32, buf: cstring, buf_size: uint) -> i32 ---

    @(link_name = "llama_adapter_lora_free")
    adapter_lora_free :: proc(adapter: ^adapter_lora) ---

    @(link_name = "llama_adapter_get_alora_n_invocation_tokens")
    adapter_get_alora_n_invocation_tokens :: proc(adapter: ^adapter_lora) -> u64 ---

    @(link_name = "llama_adapter_get_alora_invocation_tokens")
    adapter_get_alora_invocation_tokens :: proc(adapter: ^adapter_lora) -> ^token ---

    @(link_name = "llama_set_adapters_lora")
    set_adapters_lora :: proc(ctx: ^context_, adapters: [^]^adapter_lora, n_adapters: uint, scales: [^]f32) -> i32 ---

    @(link_name = "llama_set_adapter_cvec")
    set_adapter_cvec :: proc(ctx: ^context_, data: ^f32, len: uint, n_embd: i32, il_start: i32, il_end: i32) -> i32 ---

    @(link_name = "llama_memory_clear")
    memory_clear :: proc(mem: memory_t, data: b8) ---

    @(link_name = "llama_memory_seq_rm")
    memory_seq_rm :: proc(mem: memory_t, seq_id_p: seq_id, p0: pos, p1: pos) -> b8 ---

    @(link_name = "llama_memory_seq_cp")
    memory_seq_cp :: proc(mem: memory_t, seq_id_src: seq_id, seq_id_dst: seq_id, p0: pos, p1: pos) ---

    @(link_name = "llama_memory_seq_keep")
    memory_seq_keep :: proc(mem: memory_t, seq_id_p: seq_id) ---

    @(link_name = "llama_memory_seq_add")
    memory_seq_add :: proc(mem: memory_t, seq_id_p: seq_id, p0: pos, p1: pos, delta: pos) ---

    @(link_name = "llama_memory_seq_div")
    memory_seq_div :: proc(mem: memory_t, seq_id_p: seq_id, p0: pos, p1: pos, d: i32) ---

    @(link_name = "llama_memory_seq_pos_min")
    memory_seq_pos_min :: proc(mem: memory_t, seq_id_p: seq_id) -> pos ---

    @(link_name = "llama_memory_seq_pos_max")
    memory_seq_pos_max :: proc(mem: memory_t, seq_id_p: seq_id) -> pos ---

    @(link_name = "llama_memory_can_shift")
    memory_can_shift :: proc(mem: memory_t) -> b8 ---

    @(link_name = "llama_state_get_size")
    state_get_size :: proc(ctx: ^context_) -> uint ---

    @(link_name = "llama_state_get_data")
    state_get_data :: proc(ctx: ^context_, dst: ^u8, size: uint) -> uint ---

    @(link_name = "llama_state_set_data")
    state_set_data :: proc(ctx: ^context_, src: ^u8, size: uint) -> uint ---

    @(link_name = "llama_state_load_file")
    state_load_file :: proc(ctx: ^context_, path_session: cstring, tokens_out: ^token, n_token_capacity: uint, n_token_count_out: ^uint) -> b8 ---

    @(link_name = "llama_state_save_file")
    state_save_file :: proc(ctx: ^context_, path_session: cstring, tokens: [^]token, n_token_count: uint) -> b8 ---

    @(link_name = "llama_state_seq_get_size")
    state_seq_get_size :: proc(ctx: ^context_, seq_id_p: seq_id) -> uint ---

    @(link_name = "llama_state_seq_get_data")
    state_seq_get_data :: proc(ctx: ^context_, dst: ^u8, size: uint, seq_id_p: seq_id) -> uint ---

    @(link_name = "llama_state_seq_set_data")
    state_seq_set_data :: proc(ctx: ^context_, src: ^u8, size: uint, dest_seq_id: seq_id) -> uint ---

    @(link_name = "llama_state_seq_save_file")
    state_seq_save_file :: proc(ctx: ^context_, filepath: cstring, seq_id_p: seq_id, tokens: [^]token, n_token_count: uint) -> uint ---

    @(link_name = "llama_state_seq_load_file")
    state_seq_load_file :: proc(ctx: ^context_, filepath: cstring, dest_seq_id: seq_id, tokens_out: ^token, n_token_capacity: uint, n_token_count_out: ^uint) -> uint ---

    @(link_name = "llama_state_seq_get_size_ext")
    state_seq_get_size_ext :: proc(ctx: ^context_, seq_id_p: seq_id, flags: state_seq_flags) -> uint ---

    @(link_name = "llama_state_seq_get_data_ext")
    state_seq_get_data_ext :: proc(ctx: ^context_, dst: ^u8, size: uint, seq_id_p: seq_id, flags: state_seq_flags) -> uint ---

    @(link_name = "llama_state_seq_set_data_ext")
    state_seq_set_data_ext :: proc(ctx: ^context_, src: ^u8, size: uint, dest_seq_id: seq_id, flags: state_seq_flags) -> uint ---

    @(link_name = "llama_batch_get_one")
    batch_get_one :: proc(tokens: [^]token, n_tokens: i32) -> batch ---

    @(link_name = "llama_batch_init")
    batch_init :: proc(n_tokens: i32, embd_p: i32, n_seq_max: i32) -> batch ---

    @(link_name = "llama_batch_free")
    batch_free :: proc(batch_p: batch) ---

    @(link_name = "llama_encode")
    encode :: proc(ctx: ^context_, batch_p: batch) -> i32 ---

    @(link_name = "llama_decode")
    decode :: proc(ctx: ^context_, batch_p: batch) -> i32 ---

    @(link_name = "llama_batch_ext_init")
    batch_ext_init :: proc(ctx: ^context_) -> ^batch_ext ---

    @(link_name = "llama_batch_ext_free")
    batch_ext_free :: proc(batch_p: ^batch_ext) ---

    @(link_name = "llama_batch_ext_clear")
    batch_ext_clear :: proc(batch_p: ^batch_ext) ---

    @(link_name = "llama_batch_ext_add")
    batch_ext_add :: proc(batch_p: ^batch_ext, seq_id_p: seq_id) -> i32 ---

    @(link_name = "llama_batch_ext_add_token")
    batch_ext_add_token :: proc(batch_p: ^batch_ext, seq_id_p: seq_id, id: token) -> i32 ---

    @(link_name = "llama_batch_ext_add_embd")
    batch_ext_add_embd :: proc(batch_p: ^batch_ext, seq_id_p: seq_id, embd_p: embd) -> i32 ---

    @(link_name = "llama_batch_ext_add_seq")
    batch_ext_add_seq :: proc(batch_p: ^batch_ext, idx: i32, seq_id_p: seq_id) -> b8 ---

    @(link_name = "llama_batch_ext_set_embd_token")
    batch_ext_set_embd_token :: proc(batch_p: ^batch_ext, idx: i32, embd_p: embd) -> b8 ---

    @(link_name = "llama_batch_ext_set_embd_state")
    batch_ext_set_embd_state :: proc(batch_p: ^batch_ext, idx: i32, embd_p: embd) -> b8 ---

    @(link_name = "llama_batch_ext_add_embd_row")
    batch_ext_add_embd_row :: proc(batch_p: ^batch_ext, seq_id_p: seq_id, row: i32) -> i32 ---

    @(link_name = "llama_batch_ext_set_embd_state_row")
    batch_ext_set_embd_state_row :: proc(batch_p: ^batch_ext, idx: i32, row: i32) -> b8 ---

    @(link_name = "llama_batch_ext_set_output_embd")
    batch_ext_set_output_embd :: proc(batch_p: ^batch_ext, idx: i32, value: b8) -> b8 ---

    @(link_name = "llama_batch_ext_set_output_logits")
    batch_ext_set_output_logits :: proc(batch_p: ^batch_ext, idx: i32, value: b8) -> b8 ---

    @(link_name = "llama_batch_ext_set_pos")
    batch_ext_set_pos :: proc(batch_p: ^batch_ext, idx: i32, pos_p: ^pos) -> b8 ---

    @(link_name = "llama_process")
    process :: proc(ctx: ^context_, type: process_type, batch_p: ^batch_ext) -> i32 ---

    @(link_name = "llama_set_n_threads")
    set_n_threads :: proc(ctx: ^context_, n_threads: i32, n_threads_batch: i32) ---

    @(link_name = "llama_n_threads")
    n_threads :: proc(ctx: ^context_) -> i32 ---

    @(link_name = "llama_n_threads_batch")
    n_threads_batch :: proc(ctx: ^context_) -> i32 ---

    @(link_name = "llama_set_embeddings")
    set_embeddings :: proc(ctx: ^context_, embeddings: b8) ---

    @(link_name = "llama_set_causal_attn")
    set_causal_attn :: proc(ctx: ^context_, causal_attn: b8) ---

    @(link_name = "llama_get_causal_attn")
    get_causal_attn :: proc(ctx: ^context_) -> b8 ---

    @(link_name = "llama_set_abort_callback")
    set_abort_callback :: proc(ctx: ^context_, abort_callback: ggml.abort_callback, abort_callback_data: rawptr) ---

    @(link_name = "llama_synchronize")
    synchronize :: proc(ctx: ^context_) ---

    @(link_name = "llama_get_logits")
    get_logits :: proc(ctx: ^context_) -> ^f32 ---

    @(link_name = "llama_get_logits_ith")
    get_logits_ith :: proc(ctx: ^context_, i: i32) -> ^f32 ---

    @(link_name = "llama_get_embeddings")
    get_embeddings :: proc(ctx: ^context_) -> ^f32 ---

    @(link_name = "llama_get_embeddings_ith")
    get_embeddings_ith :: proc(ctx: ^context_, i: i32) -> ^f32 ---

    @(link_name = "llama_get_embeddings_seq")
    get_embeddings_seq :: proc(ctx: ^context_, seq_id_p: seq_id) -> ^f32 ---

    @(link_name = "llama_set_embeddings_nextn")
    set_embeddings_nextn :: proc(ctx: ^context_, value: b8, masked: b8) ---

    @(link_name = "llama_set_nextn_layer_offset")
    set_nextn_layer_offset :: proc(ctx: ^context_, offset: i32) ---

    @(link_name = "llama_get_embeddings_nextn")
    get_embeddings_nextn :: proc(ctx: ^context_) -> ^f32 ---

    @(link_name = "llama_get_embeddings_nextn_ith")
    get_embeddings_nextn_ith :: proc(ctx: ^context_, i: i32) -> ^f32 ---

    @(link_name = "llama_set_embeddings_layer_inp")
    set_embeddings_layer_inp :: proc(ctx: ^context_, lid: u32, value: b8) ---

    @(link_name = "llama_get_embeddings_layer_inp")
    get_embeddings_layer_inp :: proc(ctx: ^context_, lid: u32) -> ^f32 ---

    @(link_name = "llama_set_embeddings_layer_inp_dev")
    set_embeddings_layer_inp_dev :: proc(ctx: ^context_, value: b8) ---

    @(link_name = "llama_supports_embd_row")
    supports_embd_row :: proc(ctx: ^context_) -> b8 ---

    @(link_name = "llama_set_embeddings_nextn_dev")
    set_embeddings_nextn_dev :: proc(ctx: ^context_, value: b8) -> b8 ---

    @(link_name = "llama_get_embeddings_nextn_rows")
    get_embeddings_nextn_rows :: proc(ctx: ^context_, row0: i64, n_rows: i64, out: ^f32) -> b8 ---

    @(link_name = "llama_set_embeddings_nextn_rows")
    set_embeddings_nextn_rows :: proc(ctx: ^context_, row0: i64, n_rows: i64, data: ^f32) -> b8 ---

    @(link_name = "llama_set_ctx_state_src")
    set_ctx_state_src :: proc(ctx: ^context_, ctx_src: ^context_) -> b8 ---

    @(link_name = "llama_get_ctx_other")
    get_ctx_other :: proc(ctx: ^context_) -> ^context_ ---

    @(link_name = "llama_get_sampled_token_ith")
    get_sampled_token_ith :: proc(ctx: ^context_, i: i32) -> token ---

    @(link_name = "llama_get_sampled_probs_ith")
    get_sampled_probs_ith :: proc(ctx: ^context_, i: i32) -> ^f32 ---

    @(link_name = "llama_get_sampled_probs_count_ith")
    get_sampled_probs_count_ith :: proc(ctx: ^context_, i: i32) -> u32 ---

    @(link_name = "llama_get_sampled_logits_ith")
    get_sampled_logits_ith :: proc(ctx: ^context_, i: i32) -> ^f32 ---

    @(link_name = "llama_get_sampled_logits_count_ith")
    get_sampled_logits_count_ith :: proc(ctx: ^context_, i: i32) -> u32 ---

    @(link_name = "llama_get_sampled_candidates_ith")
    get_sampled_candidates_ith :: proc(ctx: ^context_, i: i32) -> ^token ---

    @(link_name = "llama_get_sampled_candidates_count_ith")
    get_sampled_candidates_count_ith :: proc(ctx: ^context_, i: i32) -> u32 ---

    @(link_name = "llama_vocab_get_text")
    vocab_get_text :: proc(vocab_p: ^vocab, token_p: token) -> cstring ---

    @(link_name = "llama_vocab_get_score")
    vocab_get_score :: proc(vocab_p: ^vocab, token_p: token) -> f32 ---

    @(link_name = "llama_vocab_get_attr")
    vocab_get_attr :: proc(vocab_p: ^vocab, token_p: token) -> token_attr ---

    @(link_name = "llama_vocab_is_eog")
    vocab_is_eog :: proc(vocab_p: ^vocab, token_p: token) -> b8 ---

    @(link_name = "llama_vocab_is_control")
    vocab_is_control :: proc(vocab_p: ^vocab, token_p: token) -> b8 ---

    @(link_name = "llama_vocab_bos")
    vocab_bos :: proc(vocab_p: ^vocab) -> token ---

    @(link_name = "llama_vocab_eos")
    vocab_eos :: proc(vocab_p: ^vocab) -> token ---

    @(link_name = "llama_vocab_eot")
    vocab_eot :: proc(vocab_p: ^vocab) -> token ---

    @(link_name = "llama_vocab_sep")
    vocab_sep :: proc(vocab_p: ^vocab) -> token ---

    @(link_name = "llama_vocab_nl")
    vocab_nl :: proc(vocab_p: ^vocab) -> token ---

    @(link_name = "llama_vocab_pad")
    vocab_pad :: proc(vocab_p: ^vocab) -> token ---

    @(link_name = "llama_vocab_mask")
    vocab_mask :: proc(vocab_p: ^vocab) -> token ---

    @(link_name = "llama_vocab_get_add_bos")
    vocab_get_add_bos :: proc(vocab_p: ^vocab) -> b8 ---

    @(link_name = "llama_vocab_get_add_eos")
    vocab_get_add_eos :: proc(vocab_p: ^vocab) -> b8 ---

    @(link_name = "llama_vocab_get_add_sep")
    vocab_get_add_sep :: proc(vocab_p: ^vocab) -> b8 ---

    @(link_name = "llama_vocab_get_suppress_tokens")
    vocab_get_suppress_tokens :: proc(vocab_p: ^vocab, n_suppress_tokens: [^]i32) -> ^token ---

    @(link_name = "llama_vocab_fim_pre")
    vocab_fim_pre :: proc(vocab_p: ^vocab) -> token ---

    @(link_name = "llama_vocab_fim_suf")
    vocab_fim_suf :: proc(vocab_p: ^vocab) -> token ---

    @(link_name = "llama_vocab_fim_mid")
    vocab_fim_mid :: proc(vocab_p: ^vocab) -> token ---

    @(link_name = "llama_vocab_fim_pad")
    vocab_fim_pad :: proc(vocab_p: ^vocab) -> token ---

    @(link_name = "llama_vocab_fim_rep")
    vocab_fim_rep :: proc(vocab_p: ^vocab) -> token ---

    @(link_name = "llama_vocab_fim_sep")
    vocab_fim_sep :: proc(vocab_p: ^vocab) -> token ---

    @(link_name = "llama_tokenize")
    tokenize :: proc(vocab_p: ^vocab, text: cstring, text_len: i32, tokens: [^]token, n_tokens_max: i32, add_special: b8, parse_special: b8) -> i32 ---

    @(link_name = "llama_token_to_piece")
    token_to_piece :: proc(vocab_p: ^vocab, token_p: token, buf: cstring, length: i32, lstrip: i32, special: b8) -> i32 ---

    @(link_name = "llama_detokenize")
    detokenize :: proc(vocab_p: ^vocab, tokens: [^]token, n_tokens: i32, text: cstring, text_len_max: i32, remove_special: b8, unparse_special: b8) -> i32 ---

    @(link_name = "llama_chat_apply_template")
    chat_apply_template :: proc(tmpl: cstring, chat: ^chat_message, n_msg: uint, add_ass: b8, buf: cstring, length: i32) -> i32 ---

    @(link_name = "llama_chat_builtin_templates")
    chat_builtin_templates :: proc(output: ^cstring, len: uint) -> i32 ---

    @(link_name = "llama_set_sampler")
    set_sampler :: proc(ctx: ^context_, seq_id_p: seq_id, smpl: ^sampler) -> b8 ---

    @(link_name = "llama_sampler_init")
    sampler_init :: proc(iface: ^sampler_i, ctx: sampler_context_t) -> ^sampler ---

    @(link_name = "llama_sampler_name")
    sampler_name :: proc(smpl: ^sampler) -> cstring ---

    @(link_name = "llama_sampler_accept")
    sampler_accept :: proc(smpl: ^sampler, token_p: token) ---

    @(link_name = "llama_sampler_apply")
    sampler_apply :: proc(smpl: ^sampler, cur_p: ^token_data_array) ---

    @(link_name = "llama_sampler_reset")
    sampler_reset :: proc(smpl: ^sampler) ---

    @(link_name = "llama_sampler_clone")
    sampler_clone :: proc(smpl: ^sampler) -> ^sampler ---

    @(link_name = "llama_sampler_copy")
    sampler_copy :: proc(src: ^sampler, dst: ^sampler) ---

    @(link_name = "llama_sampler_free")
    sampler_free :: proc(smpl: ^sampler) ---

    @(link_name = "llama_sampler_chain_init")
    sampler_chain_init :: proc(params: sampler_chain_params) -> ^sampler ---

    @(link_name = "llama_sampler_chain_add")
    sampler_chain_add :: proc(chain: ^sampler, smpl: ^sampler) ---

    @(link_name = "llama_sampler_chain_get")
    sampler_chain_get :: proc(chain: ^sampler, i: i32) -> ^sampler ---

    @(link_name = "llama_sampler_chain_n")
    sampler_chain_n :: proc(chain: ^sampler) -> i32 ---

    @(link_name = "llama_sampler_chain_remove")
    sampler_chain_remove :: proc(chain: ^sampler, i: i32) -> ^sampler ---

    @(link_name = "llama_sampler_init_greedy")
    sampler_init_greedy :: proc() -> ^sampler ---

    @(link_name = "llama_sampler_init_dist")
    sampler_init_dist :: proc(seed: u32) -> ^sampler ---

    @(link_name = "llama_sampler_init_top_k")
    sampler_init_top_k :: proc(k: i32) -> ^sampler ---

    @(link_name = "llama_sampler_init_top_p")
    sampler_init_top_p :: proc(p: f32, min_keep: uint) -> ^sampler ---

    @(link_name = "llama_sampler_init_min_p")
    sampler_init_min_p :: proc(p: f32, min_keep: uint) -> ^sampler ---

    @(link_name = "llama_sampler_init_typical")
    sampler_init_typical :: proc(p: f32, min_keep: uint) -> ^sampler ---

    @(link_name = "llama_sampler_init_temp")
    sampler_init_temp :: proc(t: f32) -> ^sampler ---

    @(link_name = "llama_sampler_init_temp_ext")
    sampler_init_temp_ext :: proc(t: f32, delta: f32, exponent: f32) -> ^sampler ---

    @(link_name = "llama_sampler_init_xtc")
    sampler_init_xtc :: proc(p: f32, t: f32, min_keep: uint, seed: u32) -> ^sampler ---

    @(link_name = "llama_sampler_init_top_n_sigma")
    sampler_init_top_n_sigma :: proc(n: f32) -> ^sampler ---

    @(link_name = "llama_sampler_init_mirostat")
    sampler_init_mirostat :: proc(n_vocab: i32, seed: u32, tau: f32, eta: f32, m: i32) -> ^sampler ---

    @(link_name = "llama_sampler_init_mirostat_v2")
    sampler_init_mirostat_v2 :: proc(seed: u32, tau: f32, eta: f32) -> ^sampler ---

    @(link_name = "llama_sampler_init_grammar")
    sampler_init_grammar :: proc(vocab_p: ^vocab, grammar_str: cstring, grammar_root: cstring) -> ^sampler ---

    @(link_name = "llama_sampler_init_grammar_lazy_patterns")
    sampler_init_grammar_lazy_patterns :: proc(vocab_p: ^vocab, grammar_str: cstring, grammar_root: cstring, trigger_patterns: [^]cstring, num_trigger_patterns: uint, trigger_tokens: [^]token, num_trigger_tokens: uint) -> ^sampler ---

    @(link_name = "llama_sampler_init_penalties")
    sampler_init_penalties :: proc(n_vocab: i32, penalty_last_n: i32, penalty_repeat: f32, penalty_freq: f32, penalty_present: f32) -> ^sampler ---

    @(link_name = "llama_sampler_init_dry")
    sampler_init_dry :: proc(vocab_p: ^vocab, dry_multiplier: f32, dry_base: f32, dry_allowed_length: i32, dry_penalty_last_n: i32, seq_breakers: [^]cstring, num_breakers: uint) -> ^sampler ---

    @(link_name = "llama_sampler_init_adaptive_p")
    sampler_init_adaptive_p :: proc(target: f32, decay: f32, seed: u32) -> ^sampler ---

    @(link_name = "llama_sampler_init_logit_bias")
    sampler_init_logit_bias :: proc(n_vocab: i32, n_logit_bias: i32, logit_bias_p: ^logit_bias) -> ^sampler ---

    @(link_name = "llama_sampler_init_infill")
    sampler_init_infill :: proc(vocab_p: ^vocab) -> ^sampler ---

    @(link_name = "llama_sampler_get_seed")
    sampler_get_seed :: proc(smpl: ^sampler) -> u32 ---

    @(link_name = "llama_sampler_sample")
    sampler_sample :: proc(smpl: ^sampler, ctx: ^context_, idx: i32) -> token ---

    @(link_name = "llama_split_path")
    split_path :: proc(split_path: cstring, maxlen: uint, path_prefix: cstring, split_no: i32, split_count: i32) -> i32 ---

    @(link_name = "llama_split_prefix")
    split_prefix :: proc(split_prefix: cstring, maxlen: uint, split_path: cstring, split_no: i32, split_count: i32) -> i32 ---

    @(link_name = "llama_print_system_info")
    print_system_info :: proc() -> cstring ---

    @(link_name = "llama_log_get")
    log_get :: proc(log_callback: ^ggml.log_callback, user_data: ^rawptr) ---

    @(link_name = "llama_log_set")
    log_set :: proc(log_callback: ggml.log_callback, user_data: rawptr) ---

    @(link_name = "llama_perf_context")
    perf_context :: proc(ctx: ^context_) -> perf_context_data ---

    @(link_name = "llama_perf_context_print")
    perf_context_print :: proc(ctx: ^context_) ---

    @(link_name = "llama_perf_context_reset")
    perf_context_reset :: proc(ctx: ^context_) ---

    @(link_name = "llama_perf_sampler")
    perf_sampler :: proc(chain: ^sampler) -> perf_sampler_data ---

    @(link_name = "llama_perf_sampler_print")
    perf_sampler_print :: proc(chain: ^sampler) ---

    @(link_name = "llama_perf_sampler_reset")
    perf_sampler_reset :: proc(chain: ^sampler) ---

    @(link_name = "llama_opt_param_filter_all")
    opt_param_filter_all :: proc(tensor: ^ggml.tensor, userdata: rawptr) -> b8 ---

    @(link_name = "llama_opt_init")
    opt_init :: proc(lctx: ^context_, model_p: ^model, lopt_params: opt_params) ---

    @(link_name = "llama_opt_epoch")
    opt_epoch :: proc(lctx: ^context_, dataset: opt_dataset_t, result_train: opt_result_t, result_eval: opt_result_t, idata_split: i64, callback_train: opt_epoch_callback, callback_eval: opt_epoch_callback) ---

}

when (ODIN_OS == .Linux) {

when (ODIN_OS == .Linux) {
    foreign import llama_runic { "../common_libs/linux/libggml.a", "system:stdc++", "system:vulkan", "system:gomp", "../common_libs/linux/libggml-base.a", "../common_libs/linux/libggml-cpu.a", "../common_libs/linux/libggml-vulkan.a", "../common_libs/linux/libllama.a", "../common_libs/linux/libllama-common.a", "../common_libs/linux/libmtmd.a" }
} 

}

when (ODIN_OS == .Windows) {

when (ODIN_OS == .Windows) {
    foreign import llama_runic { "../common_libs/windows/ggml.lib", "system:ucrt.lib", "system:advapi32.lib", "system:vulkan-1.lib", "../common_libs/windows/ggml-base.lib", "../common_libs/windows/ggml-cpu.lib", "../common_libs/windows/ggml-vulkan.lib", "../common_libs/windows/llama.lib", "../common_libs/windows/llama-common.lib", "../common_libs/windows/mtmd.lib" }
} 

}

