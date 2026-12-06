#+build linux amd64, windows amd64
package ggml

BACKEND_API :: `extern`
BACKEND_META_MAX_DEVICES :: 16

abort_callback_t :: #type proc "c" (error_message: cstring)
status :: enum i32 {STATUS_ALLOC_FAILED = -2, STATUS_FAILED = -1, STATUS_SUCCESS = 0, STATUS_ABORTED = 1 }
fp16_t :: u16
bf16_t :: struct {
    bits: u16,
}
fp8_e4m3_t :: struct {
    bits: u8,
}
type :: enum u32 {TYPE_F32 = 0, TYPE_F16 = 1, TYPE_Q4_0 = 2, TYPE_Q4_1 = 3, TYPE_Q5_0 = 6, TYPE_Q5_1 = 7, TYPE_Q8_0 = 8, TYPE_Q8_1 = 9, TYPE_Q2_K = 10, TYPE_Q3_K = 11, TYPE_Q4_K = 12, TYPE_Q5_K = 13, TYPE_Q6_K = 14, TYPE_Q8_K = 15, TYPE_IQ2_XXS = 16, TYPE_IQ2_XS = 17, TYPE_IQ3_XXS = 18, TYPE_IQ1_S = 19, TYPE_IQ4_NL = 20, TYPE_IQ3_S = 21, TYPE_IQ2_S = 22, TYPE_IQ4_XS = 23, TYPE_I8 = 24, TYPE_I16 = 25, TYPE_I32 = 26, TYPE_I64 = 27, TYPE_F64 = 28, TYPE_IQ1_M = 29, TYPE_BF16 = 30, TYPE_TQ1_0 = 34, TYPE_TQ2_0 = 35, TYPE_MXFP4 = 39, TYPE_NVFP4 = 40, TYPE_Q1_0 = 41, TYPE_Q2_0 = 42, TYPE_F8_E4M3 = 43, TYPE_COUNT = 44 }
prec :: enum u32 {PREC_UNDEFINED = 0, PREC_F32 = 10, PREC_BF16 = 15, PREC_F16 = 20, PREC_Q8 = 30, PREC_Q4 = 40 }
op_hint :: enum u32 {HINT_NONE = 0, HINT_SRC0_IS_HADAMARD = 1 }
ftype :: enum i32 {FTYPE_UNKNOWN = -1, FTYPE_ALL_F32 = 0, FTYPE_MOSTLY_F16 = 1, FTYPE_MOSTLY_Q4_0 = 2, FTYPE_MOSTLY_Q4_1 = 3, FTYPE_MOSTLY_Q4_1_SOME_F16 = 4, FTYPE_MOSTLY_Q8_0 = 7, FTYPE_MOSTLY_Q5_0 = 8, FTYPE_MOSTLY_Q5_1 = 9, FTYPE_MOSTLY_Q2_K = 10, FTYPE_MOSTLY_Q3_K = 11, FTYPE_MOSTLY_Q4_K = 12, FTYPE_MOSTLY_Q5_K = 13, FTYPE_MOSTLY_Q6_K = 14, FTYPE_MOSTLY_IQ2_XXS = 15, FTYPE_MOSTLY_IQ2_XS = 16, FTYPE_MOSTLY_IQ3_XXS = 17, FTYPE_MOSTLY_IQ1_S = 18, FTYPE_MOSTLY_IQ4_NL = 19, FTYPE_MOSTLY_IQ3_S = 20, FTYPE_MOSTLY_IQ2_S = 21, FTYPE_MOSTLY_IQ4_XS = 22, FTYPE_MOSTLY_IQ1_M = 23, FTYPE_MOSTLY_BF16 = 24, FTYPE_MOSTLY_MXFP4 = 25, FTYPE_MOSTLY_NVFP4 = 26, FTYPE_MOSTLY_Q1_0 = 27, FTYPE_MOSTLY_Q2_0 = 28, FTYPE_MOSTLY_F8_E4M3 = 29 }
op :: enum u32 {OP_NONE = 0, OP_DUP = 1, OP_ADD = 2, OP_ADD_ID = 3, OP_ACC = 4, OP_SUB = 5, OP_MUL = 6, OP_DIV = 7, OP_SQR = 8, OP_SQRT = 9, OP_LOG = 10, OP_SIN = 11, OP_COS = 12, OP_SUM = 13, OP_SUM_ROWS = 14, OP_CUMSUM = 15, OP_MEAN = 16, OP_ARGMAX = 17, OP_COUNT_EQUAL = 18, OP_REPEAT = 19, OP_REPEAT_BACK = 20, OP_CONCAT = 21, OP_SILU_BACK = 22, OP_NORM = 23, OP_RMS_NORM = 24, OP_RMS_NORM_BACK = 25, OP_GROUP_NORM = 26, OP_L2_NORM = 27, OP_MUL_MAT = 28, OP_MUL_MAT_ID = 29, OP_OUT_PROD = 30, OP_SCALE = 31, OP_SET = 32, OP_CPY = 33, OP_CONT = 34, OP_RESHAPE = 35, OP_VIEW = 36, OP_PERMUTE = 37, OP_TRANSPOSE = 38, OP_GET_ROWS = 39, OP_GET_ROWS_BACK = 40, OP_SET_ROWS = 41, OP_DIAG = 42, OP_SOFT_MAX = 43, OP_SOFT_MAX_BACK = 44, OP_ROPE = 45, OP_ROPE_BACK = 46, OP_CLAMP = 47, OP_CONV_TRANSPOSE_1D = 48, OP_IM2COL = 49, OP_IM2COL_BACK = 50, OP_IM2COL_3D = 51, OP_COL2IM_1D = 52, OP_CONV_2D = 53, OP_CONV_3D = 54, OP_CONV_2D_DW = 55, OP_CONV_TRANSPOSE_2D = 56, OP_POOL_1D = 57, OP_POOL_2D = 58, OP_POOL_2D_BACK = 59, OP_UPSCALE = 60, OP_PAD = 61, OP_PAD_REFLECT_1D = 62, OP_ROLL = 63, OP_ARANGE = 64, OP_TIMESTEP_EMBEDDING = 65, OP_ARGSORT = 66, OP_TOP_K = 67, OP_LEAKY_RELU = 68, OP_TRI = 69, OP_FILL = 70, OP_FLASH_ATTN_EXT = 71, OP_FLASH_ATTN_BACK = 72, OP_SSM_CONV = 73, OP_SSM_SCAN = 74, OP_WIN_PART = 75, OP_WIN_UNPART = 76, OP_GET_REL_POS = 77, OP_ADD_REL_POS = 78, OP_RWKV_WKV6 = 79, OP_GATED_LINEAR_ATTN = 80, OP_RWKV_WKV7 = 81, OP_SOLVE_TRI = 82, OP_GATED_DELTA_NET = 83, OP_LIGHTNING_INDEXER = 84, OP_DSV4_HC_COMB = 85, OP_DSV4_HC_PRE = 86, OP_DSV4_HC_POST = 87, OP_TOP_K_MASK = 88, OP_UNARY = 89, OP_MAP_CUSTOM1 = 90, OP_MAP_CUSTOM2 = 91, OP_MAP_CUSTOM3 = 92, OP_CUSTOM = 93, OP_CROSS_ENTROPY_LOSS = 94, OP_CROSS_ENTROPY_LOSS_BACK = 95, OP_OPT_STEP_ADAMW = 96, OP_OPT_STEP_SGD = 97, OP_GLU = 98, OP_SLEEP = 99, OP_SIGMOID_BACK = 100, OP_COUNT = 101 }
unary_op :: enum u32 {UNARY_OP_ABS = 0, UNARY_OP_SGN = 1, UNARY_OP_NEG = 2, UNARY_OP_STEP = 3, UNARY_OP_TANH = 4, UNARY_OP_ELU = 5, UNARY_OP_RELU = 6, UNARY_OP_SIGMOID = 7, UNARY_OP_GELU = 8, UNARY_OP_GELU_QUICK = 9, UNARY_OP_SILU = 10, UNARY_OP_HARDSWISH = 11, UNARY_OP_HARDSIGMOID = 12, UNARY_OP_EXP = 13, UNARY_OP_EXPM1 = 14, UNARY_OP_SOFTPLUS = 15, UNARY_OP_GELU_ERF = 16, UNARY_OP_XIELU = 17, UNARY_OP_FLOOR = 18, UNARY_OP_CEIL = 19, UNARY_OP_ROUND = 20, UNARY_OP_TRUNC = 21, UNARY_OP_COUNT = 22 }
glu_op :: enum u32 {GLU_OP_REGLU = 0, GLU_OP_GEGLU = 1, GLU_OP_SWIGLU = 2, GLU_OP_SWIGLU_OAI = 3, GLU_OP_GEGLU_ERF = 4, GLU_OP_GEGLU_QUICK = 5, GLU_OP_SWIGLU_CLAMP = 6, GLU_OP_COUNT = 7 }
object_type :: enum u32 {OBJECT_TYPE_TENSOR = 0, OBJECT_TYPE_GRAPH = 1, OBJECT_TYPE_WORK_BUFFER = 2 }
log_level :: enum u32 {LOG_LEVEL_NONE = 0, LOG_LEVEL_DEBUG = 1, LOG_LEVEL_INFO = 2, LOG_LEVEL_WARN = 3, LOG_LEVEL_ERROR = 4, LOG_LEVEL_CONT = 5 }
tensor_flag :: enum u32 {TENSOR_FLAG_INPUT = 1, TENSOR_FLAG_OUTPUT = 2, TENSOR_FLAG_PARAM = 4, TENSOR_FLAG_LOSS = 8, TENSOR_FLAG_COMPUTE = 16 }
tri_type :: enum u32 {TRI_TYPE_UPPER_DIAG = 0, TRI_TYPE_UPPER = 1, TRI_TYPE_LOWER_DIAG = 2, TRI_TYPE_LOWER = 3 }
init_params :: struct {
    mem_size: uint,
    mem_buffer: rawptr,
    no_alloc: b8,
}
backend_buffer :: struct #packed {}
tensor :: struct {
    type_m: type,
    buffer: ^backend_buffer,
    ne: [4]i64,
    nb: [4]uint,
    op_m: op,
    op_params: [16]i32,
    flags: i32,
    src: [10]^tensor,
    view_src: ^tensor,
    view_offs: uint,
    data: rawptr,
    name: [64]i8,
    extra: rawptr,
    padding: [8]i8,
}
tensor_t :: ^tensor
abort_callback :: #type proc "c" (data: rawptr) -> b8
guid :: [16]u8
guid_t :: ^guid
op_pool :: enum u32 {OP_POOL_MAX = 0, OP_POOL_AVG = 1, OP_POOL_COUNT = 2 }
scale_mode :: enum u32 {SCALE_MODE_NEAREST = 0, SCALE_MODE_BILINEAR = 1, SCALE_MODE_BICUBIC = 2, SCALE_MODE_COUNT = 3 }
scale_flag :: enum u32 {SCALE_FLAG_ALIGN_CORNERS = 256, SCALE_FLAG_ANTIALIAS = 512 }
sort_order :: enum u32 {SORT_ORDER_ASC = 0, SORT_ORDER_DESC = 1 }
custom1_op_t :: #type proc "c" (dst: ^tensor, a: ^tensor, ith: i32, nth: i32, userdata: rawptr)
custom2_op_t :: #type proc "c" (dst: ^tensor, a: ^tensor, b: ^tensor, ith: i32, nth: i32, userdata: rawptr)
custom3_op_t :: #type proc "c" (dst: ^tensor, a: ^tensor, b: ^tensor, c: ^tensor, ith: i32, nth: i32, userdata: rawptr)
custom_op_t :: #type proc "c" (dst: ^tensor, ith: i32, nth: i32, userdata: rawptr)
log_callback :: #type proc "c" (level: log_level, text: cstring, user_data: rawptr)
to_float_t :: #type proc "c" (x: rawptr, y: ^f32, k: i64)
from_float_t :: #type proc "c" (x: ^f32, y: rawptr, k: i64)
type_traits :: struct {
    type_name: cstring,
    blck_size: i64,
    blck_size_interleave: i64,
    type_size: uint,
    is_quantized: b8,
    to_float: to_float_t,
    from_float_ref: from_float_t,
}
sched_priority :: enum i32 {SCHED_PRIO_LOW = -1, SCHED_PRIO_NORMAL = 0, SCHED_PRIO_MEDIUM = 1, SCHED_PRIO_HIGH = 2, SCHED_PRIO_REALTIME = 3 }
threadpool_params :: struct {
    cpumask: [512]b8,
    n_threads: i32,
    prio: sched_priority,
    poll: u32,
    strict_cpu: b8,
    paused: b8,
}
threadpool :: rawptr
threadpool_t :: ^threadpool
backend_buffer_type :: rawptr
backend_buffer_type_t :: ^backend_buffer_type
backend_buffer_t :: ^backend_buffer
backend_event :: struct #packed {}
backend_event_t :: ^backend_event
backend :: rawptr
backend_t :: ^backend
backend_graph_plan_t :: rawptr
backend_reg :: struct #packed {}
backend_reg_t :: ^backend_reg
backend_device :: struct #packed {}
backend_dev_t :: ^backend_device
backend_buffer_usage :: enum u32 {BACKEND_BUFFER_USAGE_ANY = 0, BACKEND_BUFFER_USAGE_WEIGHTS = 1, BACKEND_BUFFER_USAGE_COMPUTE = 2 }
backend_dev_type :: enum u32 {BACKEND_DEVICE_TYPE_CPU = 0, BACKEND_DEVICE_TYPE_GPU = 1, BACKEND_DEVICE_TYPE_IGPU = 2, BACKEND_DEVICE_TYPE_ACCEL = 3, BACKEND_DEVICE_TYPE_META = 4 }
backend_dev_caps :: struct {
    async: b8,
    host_buffer: b8,
    buffer_from_host_ptr: b8,
    events: b8,
    mmap_support: b8,
    fast_async_host_input: b8,
}
backend_dev_props :: struct {
    name: cstring,
    description: cstring,
    memory_free: uint,
    memory_total: uint,
    type_m: backend_dev_type,
    device_id: cstring,
    caps: backend_dev_caps,
}
backend_comm_init_t :: #type proc "c" (backends: [^]backend_t, n_backends: uint) -> rawptr
backend_comm_bootstrap_callback :: #type proc "c" (user_data: rawptr, send_buf: rawptr, recv_buf: rawptr, size: uint) -> b8
backend_comm_init_rank_t :: #type proc "c" (backend_p: backend_t, rank: i32, world_size: i32, bootstrap_callback: backend_comm_bootstrap_callback, bootstrap_callback_data: rawptr) -> rawptr
backend_comm_free_t :: #type proc "c" (comm_ctx: rawptr)
backend_comm_allreduce_tensor_t :: #type proc "c" (comm_ctx: rawptr, tensors: [^]^tensor) -> b8
backend_split_buffer_type_t :: #type proc "c" (main_device: i32, tensor_split: ^f32) -> backend_buffer_type_t
backend_set_n_threads_t :: #type proc "c" (backend_p: backend_t, n_threads: i32)
backend_dev_get_extra_bufts_t :: #type proc "c" (device: backend_dev_t) -> ^backend_buffer_type_t
backend_set_abort_callback_t :: #type proc "c" (backend_p: backend_t, abort_callback_p: abort_callback, abort_callback_data: rawptr)
backend_feature :: struct {
    name: cstring,
    value: cstring,
}
backend_get_features_t :: #type proc "c" (reg: backend_reg_t) -> ^backend_feature
backend_sched :: struct #packed {}
backend_sched_t :: ^backend_sched
backend_sched_eval_callback :: #type proc "c" (t: ^tensor, ask: b8, user_data: rawptr) -> b8
cgraph :: rawptr
backend_sched_copy_callback :: #type proc "c" (backend_p: backend_t, src: ^tensor, dst: ^tensor, graph: ^cgraph, user_data: rawptr) -> b8
backend_sched_realloc_callback :: #type proc "c" (sched: backend_sched_t, graph: ^cgraph, backend_ids_changed: b8, graph_size_changed: b8, user_data: rawptr)
backend_meta_split_axis :: enum u32 {BACKEND_SPLIT_AXIS_0 = 0, BACKEND_SPLIT_AXIS_1 = 1, BACKEND_SPLIT_AXIS_2 = 2, BACKEND_SPLIT_AXIS_3 = 3, BACKEND_SPLIT_AXIS_MIRRORED = 10, BACKEND_SPLIT_AXIS_PARTIAL = 11, BACKEND_SPLIT_AXIS_NONE = 98, BACKEND_SPLIT_AXIS_UNKNOWN = 99 }
backend_meta_split_state :: struct {
    axis: backend_meta_split_axis,
    ne: [256]i64,
    nr: [16]u32,
    n_segments: u32,
}
backend_meta_get_split_state_t :: #type proc "c" (tensor_p: ^tensor, userdata: rawptr) -> backend_meta_split_state
context_ :: rawptr
backend_graph_copy :: struct {
    buffer: backend_buffer_t,
    ctx_allocated: ^context_,
    ctx_unallocated: ^context_,
    graph: ^cgraph,
}
backend_eval_callback :: #type proc "c" (node_index: i32, t1: ^tensor, t2: ^tensor, user_data: rawptr) -> b8
object :: rawptr

@(default_calling_convention = "c")
foreign ggml_runic {
    @(link_name = "ggml_set_abort_callback")
    set_abort_callback :: proc(callback: abort_callback_t) -> abort_callback_t ---

    @(link_name = "ggml_abort")
    abort :: proc(file: cstring, line: i32, fmt: cstring, #c_vararg var_args: ..any) ---

    @(link_name = "ggml_status_to_string")
    status_to_string :: proc(status_p: status) -> cstring ---

    @(link_name = "ggml_fp16_to_fp32")
    fp16_to_fp32 :: proc(param0: fp16_t) -> f32 ---

    @(link_name = "ggml_fp32_to_fp16")
    fp32_to_fp16 :: proc(param0: f32) -> fp16_t ---

    @(link_name = "ggml_fp16_to_fp32_row")
    fp16_to_fp32_row :: proc(param0: ^fp16_t, param1: ^f32, param2: i64) ---

    @(link_name = "ggml_fp32_to_fp16_row")
    fp32_to_fp16_row :: proc(param0: ^f32, param1: ^fp16_t, param2: i64) ---

    @(link_name = "ggml_fp32_to_bf16")
    fp32_to_bf16 :: proc(param0: f32) -> bf16_t ---

    @(link_name = "ggml_bf16_to_fp32")
    bf16_to_fp32 :: proc(param0: bf16_t) -> f32 ---

    @(link_name = "ggml_bf16_to_fp32_row")
    bf16_to_fp32_row :: proc(param0: ^bf16_t, param1: ^f32, param2: i64) ---

    @(link_name = "ggml_fp32_to_bf16_row_ref")
    fp32_to_bf16_row_ref :: proc(param0: ^f32, param1: ^bf16_t, param2: i64) ---

    @(link_name = "ggml_fp32_to_bf16_row")
    fp32_to_bf16_row :: proc(param0: ^f32, param1: ^bf16_t, param2: i64) ---

    @(link_name = "ggml_guid_matches")
    guid_matches :: proc(guid_a: guid_t, guid_b: guid_t) -> b8 ---

    @(link_name = "ggml_version")
    version :: proc() -> cstring ---

    @(link_name = "ggml_commit")
    commit :: proc() -> cstring ---

    @(link_name = "ggml_time_init")
    time_init :: proc() ---

    @(link_name = "ggml_time_ms")
    time_ms :: proc() -> i64 ---

    @(link_name = "ggml_time_us")
    time_us :: proc() -> i64 ---

    @(link_name = "ggml_cycles")
    cycles :: proc() -> i64 ---

    @(link_name = "ggml_cycles_per_ms")
    cycles_per_ms :: proc() -> i64 ---

    @(link_name = "ggml_fopen")
    fopen :: proc(fname: cstring, mode: cstring) -> ^i32 ---

    @(link_name = "ggml_print_object")
    print_object :: proc(obj: ^object) ---

    @(link_name = "ggml_print_objects")
    print_objects :: proc(ctx: ^context_) ---

    @(link_name = "ggml_nelements")
    nelements :: proc(tensor_p: ^tensor) -> i64 ---

    @(link_name = "ggml_nrows")
    nrows :: proc(tensor_p: ^tensor) -> i64 ---

    @(link_name = "ggml_nbytes")
    nbytes :: proc(tensor_p: ^tensor) -> uint ---

    @(link_name = "ggml_nbytes_pad")
    nbytes_pad :: proc(tensor_p: ^tensor) -> uint ---

    @(link_name = "ggml_blck_size")
    blck_size :: proc(type_p: type) -> i64 ---

    @(link_name = "ggml_type_size")
    type_size :: proc(type_p: type) -> uint ---

    @(link_name = "ggml_row_size")
    row_size :: proc(type_p: type, ne: i64) -> uint ---

    @(link_name = "ggml_type_name")
    type_name :: proc(type_p: type) -> cstring ---

    @(link_name = "ggml_op_name")
    op_name :: proc(op_p: op) -> cstring ---

    @(link_name = "ggml_op_symbol")
    op_symbol :: proc(op_p: op) -> cstring ---

    @(link_name = "ggml_unary_op_name")
    unary_op_name :: proc(op_p: unary_op) -> cstring ---

    @(link_name = "ggml_glu_op_name")
    glu_op_name :: proc(op_p: glu_op) -> cstring ---

    @(link_name = "ggml_op_desc")
    op_desc :: proc(t: ^tensor) -> cstring ---

    @(link_name = "ggml_element_size")
    element_size :: proc(tensor_p: ^tensor) -> uint ---

    @(link_name = "ggml_is_quantized")
    is_quantized :: proc(type_p: type) -> b8 ---

    @(link_name = "ggml_ftype_to_ggml_type")
    ftype_to_ggml_type :: proc(ftype_p: ftype) -> type ---

    @(link_name = "ggml_is_transposed")
    is_transposed :: proc(tensor_p: ^tensor) -> b8 ---

    @(link_name = "ggml_is_permuted")
    is_permuted :: proc(tensor_p: ^tensor) -> b8 ---

    @(link_name = "ggml_is_empty")
    is_empty :: proc(tensor_p: ^tensor) -> b8 ---

    @(link_name = "ggml_is_view")
    is_view :: proc(tensor_p: ^tensor) -> b8 ---

    @(link_name = "ggml_is_scalar")
    is_scalar :: proc(tensor_p: ^tensor) -> b8 ---

    @(link_name = "ggml_is_vector")
    is_vector :: proc(tensor_p: ^tensor) -> b8 ---

    @(link_name = "ggml_is_matrix")
    is_matrix :: proc(tensor_p: ^tensor) -> b8 ---

    @(link_name = "ggml_is_3d")
    is_3d :: proc(tensor_p: ^tensor) -> b8 ---

    @(link_name = "ggml_n_dims")
    n_dims :: proc(tensor_p: ^tensor) -> i32 ---

    @(link_name = "ggml_is_contiguous")
    is_contiguous :: proc(tensor_p: ^tensor) -> b8 ---

    @(link_name = "ggml_is_contiguous_0")
    is_contiguous_0 :: proc(tensor_p: ^tensor) -> b8 ---

    @(link_name = "ggml_is_contiguous_1")
    is_contiguous_1 :: proc(tensor_p: ^tensor) -> b8 ---

    @(link_name = "ggml_is_contiguous_2")
    is_contiguous_2 :: proc(tensor_p: ^tensor) -> b8 ---

    @(link_name = "ggml_is_contiguous_to_1")
    is_contiguous_to_1 :: proc(tensor_p: ^tensor) -> b8 ---

    @(link_name = "ggml_is_contiguous_to_2")
    is_contiguous_to_2 :: proc(tensor_p: ^tensor) -> b8 ---

    @(link_name = "ggml_is_contiguous_to_3")
    is_contiguous_to_3 :: proc(tensor_p: ^tensor) -> b8 ---

    @(link_name = "ggml_is_contiguously_allocated")
    is_contiguously_allocated :: proc(tensor_p: ^tensor) -> b8 ---

    @(link_name = "ggml_is_contiguous_channels")
    is_contiguous_channels :: proc(tensor_p: ^tensor) -> b8 ---

    @(link_name = "ggml_is_contiguous_rows")
    is_contiguous_rows :: proc(tensor_p: ^tensor) -> b8 ---

    @(link_name = "ggml_are_same_shape")
    are_same_shape :: proc(t0: ^tensor, t1: ^tensor) -> b8 ---

    @(link_name = "ggml_are_same_stride")
    are_same_stride :: proc(t0: ^tensor, t1: ^tensor) -> b8 ---

    @(link_name = "ggml_can_repeat")
    can_repeat :: proc(t0: ^tensor, t1: ^tensor) -> b8 ---

    @(link_name = "ggml_tensor_overhead")
    tensor_overhead :: proc() -> uint ---

    @(link_name = "ggml_validate_row_data")
    validate_row_data :: proc(type_p: type, data: rawptr, nbytes: uint) -> b8 ---

    @(link_name = "ggml_init")
    init :: proc(params: init_params) -> ^context_ ---

    @(link_name = "ggml_reset")
    reset :: proc(ctx: ^context_) ---

    @(link_name = "ggml_free")
    free :: proc(ctx: ^context_) ---

    @(link_name = "ggml_used_mem")
    used_mem :: proc(ctx: ^context_) -> uint ---

    @(link_name = "ggml_get_no_alloc")
    get_no_alloc :: proc(ctx: ^context_) -> b8 ---

    @(link_name = "ggml_set_no_alloc")
    set_no_alloc :: proc(ctx: ^context_, no_alloc: b8) ---

    @(link_name = "ggml_get_mem_buffer")
    get_mem_buffer :: proc(ctx: ^context_) -> rawptr ---

    @(link_name = "ggml_get_mem_size")
    get_mem_size :: proc(ctx: ^context_) -> uint ---

    @(link_name = "ggml_get_max_tensor_size")
    get_max_tensor_size :: proc(ctx: ^context_) -> uint ---

    @(link_name = "ggml_new_tensor")
    new_tensor :: proc(ctx: ^context_, type_p: type, n_dims: i32, ne: ^i64) -> ^tensor ---

    @(link_name = "ggml_new_tensor_1d")
    new_tensor_1d :: proc(ctx: ^context_, type_p: type, ne0: i64) -> ^tensor ---

    @(link_name = "ggml_new_tensor_2d")
    new_tensor_2d :: proc(ctx: ^context_, type_p: type, ne0: i64, ne1: i64) -> ^tensor ---

    @(link_name = "ggml_new_tensor_3d")
    new_tensor_3d :: proc(ctx: ^context_, type_p: type, ne0: i64, ne1: i64, ne2: i64) -> ^tensor ---

    @(link_name = "ggml_new_tensor_4d")
    new_tensor_4d :: proc(ctx: ^context_, type_p: type, ne0: i64, ne1: i64, ne2: i64, ne3: i64) -> ^tensor ---

    @(link_name = "ggml_new_buffer")
    new_buffer :: proc(ctx: ^context_, nbytes: uint) -> rawptr ---

    @(link_name = "ggml_dup_tensor")
    dup_tensor :: proc(ctx: ^context_, src: ^tensor) -> ^tensor ---

    @(link_name = "ggml_view_tensor")
    view_tensor :: proc(ctx: ^context_, src: ^tensor) -> ^tensor ---

    @(link_name = "ggml_get_first_tensor")
    get_first_tensor :: proc(ctx: ^context_) -> ^tensor ---

    @(link_name = "ggml_get_next_tensor")
    get_next_tensor :: proc(ctx: ^context_, tensor_p: ^tensor) -> ^tensor ---

    @(link_name = "ggml_get_tensor")
    get_tensor :: proc(ctx: ^context_, name: cstring) -> ^tensor ---

    @(link_name = "ggml_unravel_index")
    unravel_index :: proc(tensor_p: ^tensor, i: i64, i0: ^i64, i1: ^i64, i2: ^i64, i3: ^i64) ---

    @(link_name = "ggml_get_unary_op")
    get_unary_op :: proc(tensor_p: ^tensor) -> unary_op ---

    @(link_name = "ggml_get_glu_op")
    get_glu_op :: proc(tensor_p: ^tensor) -> glu_op ---

    @(link_name = "ggml_get_data")
    get_data :: proc(tensor_p: ^tensor) -> rawptr ---

    @(link_name = "ggml_get_data_f32")
    get_data_f32 :: proc(tensor_p: ^tensor) -> ^f32 ---

    @(link_name = "ggml_get_name")
    get_name :: proc(tensor_p: ^tensor) -> cstring ---

    @(link_name = "ggml_set_name")
    set_name :: proc(tensor_p: ^tensor, name: cstring) -> ^tensor ---

    @(link_name = "ggml_format_name")
    format_name :: proc(tensor_p: ^tensor, fmt: cstring, #c_vararg var_args: ..any) -> ^tensor ---

    @(link_name = "ggml_set_input")
    set_input :: proc(tensor_p: ^tensor) ---

    @(link_name = "ggml_set_output")
    set_output :: proc(tensor_p: ^tensor) ---

    @(link_name = "ggml_set_param")
    set_param :: proc(tensor_p: ^tensor) ---

    @(link_name = "ggml_set_loss")
    set_loss :: proc(tensor_p: ^tensor) ---

    @(link_name = "ggml_dup")
    dup :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_dup_inplace")
    dup_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_add")
    add :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_add_inplace")
    add_inplace :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_add_cast")
    add_cast :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, type_p: type) -> ^tensor ---

    @(link_name = "ggml_add_id")
    add_id :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, ids: [^]tensor) -> ^tensor ---

    @(link_name = "ggml_acc")
    acc :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, nb1: uint, nb2: uint, nb3: uint, offset: uint) -> ^tensor ---

    @(link_name = "ggml_acc_inplace")
    acc_inplace :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, nb1: uint, nb2: uint, nb3: uint, offset: uint) -> ^tensor ---

    @(link_name = "ggml_sub")
    sub :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_sub_inplace")
    sub_inplace :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_mul")
    mul :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_mul_inplace")
    mul_inplace :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_div")
    div :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_div_inplace")
    div_inplace :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_sqr")
    sqr :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_sqr_inplace")
    sqr_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_sqrt")
    sqrt :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_sqrt_inplace")
    sqrt_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_log")
    log :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_log_inplace")
    log_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_expm1")
    expm1 :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_expm1_inplace")
    expm1_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_softplus")
    softplus :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_softplus_inplace")
    softplus_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_sin")
    sin :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_sin_inplace")
    sin_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_cos")
    cos :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_cos_inplace")
    cos_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_sum")
    sum :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_sum_rows")
    sum_rows :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_cumsum")
    cumsum :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_mean")
    mean :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_argmax")
    argmax :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_count_equal")
    count_equal :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_repeat")
    repeat :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_repeat_4d")
    repeat_4d :: proc(ctx: ^context_, a: ^tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64) -> ^tensor ---

    @(link_name = "ggml_repeat_back")
    repeat_back :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_concat")
    concat :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, dim: i32) -> ^tensor ---

    @(link_name = "ggml_abs")
    abs :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_abs_inplace")
    abs_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_sgn")
    sgn :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_sgn_inplace")
    sgn_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_neg")
    neg :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_neg_inplace")
    neg_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_step")
    step :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_step_inplace")
    step_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_tanh")
    tanh :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_tanh_inplace")
    tanh_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_elu")
    elu :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_elu_inplace")
    elu_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_relu")
    relu :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_leaky_relu")
    leaky_relu :: proc(ctx: ^context_, a: ^tensor, negative_slope: f32, inplace: b8) -> ^tensor ---

    @(link_name = "ggml_relu_inplace")
    relu_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_sigmoid")
    sigmoid :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_sigmoid_inplace")
    sigmoid_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_gelu")
    gelu :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_gelu_inplace")
    gelu_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_gelu_erf")
    gelu_erf :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_gelu_erf_inplace")
    gelu_erf_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_gelu_quick")
    gelu_quick :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_gelu_quick_inplace")
    gelu_quick_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_silu")
    silu :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_silu_inplace")
    silu_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_silu_back")
    silu_back :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_sigmoid_back")
    sigmoid_back :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_hardswish")
    hardswish :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_hardsigmoid")
    hardsigmoid :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_exp")
    exp :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_exp_inplace")
    exp_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_floor")
    floor :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_floor_inplace")
    floor_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_ceil")
    ceil :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_ceil_inplace")
    ceil_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_round")
    round :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_round_inplace")
    round_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_trunc")
    trunc :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_trunc_inplace")
    trunc_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_xielu")
    xielu :: proc(ctx: ^context_, a: ^tensor, alpha_n: f32, alpha_p: f32, beta: f32, eps: f32) -> ^tensor ---

    @(link_name = "ggml_glu")
    glu :: proc(ctx: ^context_, a: ^tensor, op_p: glu_op, swapped: b8) -> ^tensor ---

    @(link_name = "ggml_reglu")
    reglu :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_reglu_swapped")
    reglu_swapped :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_geglu")
    geglu :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_geglu_swapped")
    geglu_swapped :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_swiglu")
    swiglu :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_swiglu_swapped")
    swiglu_swapped :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_geglu_erf")
    geglu_erf :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_geglu_erf_swapped")
    geglu_erf_swapped :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_geglu_quick")
    geglu_quick :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_geglu_quick_swapped")
    geglu_quick_swapped :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_glu_split")
    glu_split :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, op_p: glu_op) -> ^tensor ---

    @(link_name = "ggml_reglu_split")
    reglu_split :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_geglu_split")
    geglu_split :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_swiglu_split")
    swiglu_split :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_geglu_erf_split")
    geglu_erf_split :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_geglu_quick_split")
    geglu_quick_split :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_swiglu_oai")
    swiglu_oai :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, alpha: f32, limit: f32) -> ^tensor ---

    @(link_name = "ggml_swiglu_clamp")
    swiglu_clamp :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, limit: f32) -> ^tensor ---

    @(link_name = "ggml_norm")
    norm :: proc(ctx: ^context_, a: ^tensor, eps: f32) -> ^tensor ---

    @(link_name = "ggml_norm_inplace")
    norm_inplace :: proc(ctx: ^context_, a: ^tensor, eps: f32) -> ^tensor ---

    @(link_name = "ggml_rms_norm")
    rms_norm :: proc(ctx: ^context_, a: ^tensor, eps: f32) -> ^tensor ---

    @(link_name = "ggml_rms_norm_inplace")
    rms_norm_inplace :: proc(ctx: ^context_, a: ^tensor, eps: f32) -> ^tensor ---

    @(link_name = "ggml_group_norm")
    group_norm :: proc(ctx: ^context_, a: ^tensor, n_groups: i32, eps: f32) -> ^tensor ---

    @(link_name = "ggml_group_norm_inplace")
    group_norm_inplace :: proc(ctx: ^context_, a: ^tensor, n_groups: i32, eps: f32) -> ^tensor ---

    @(link_name = "ggml_l2_norm")
    l2_norm :: proc(ctx: ^context_, a: ^tensor, eps: f32) -> ^tensor ---

    @(link_name = "ggml_l2_norm_inplace")
    l2_norm_inplace :: proc(ctx: ^context_, a: ^tensor, eps: f32) -> ^tensor ---

    @(link_name = "ggml_rms_norm_back")
    rms_norm_back :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, eps: f32) -> ^tensor ---

    @(link_name = "ggml_prec_set_acc")
    prec_set_acc :: proc(a: ^tensor, prec_p: prec) -> b8 ---

    @(link_name = "ggml_prec_set_src")
    prec_set_src :: proc(a: ^tensor, prec_p: prec, idx: i32) -> b8 ---

    @(link_name = "ggml_prec_get_acc")
    prec_get_acc :: proc(a: ^tensor) -> prec ---

    @(link_name = "ggml_prec_get_src")
    prec_get_src :: proc(a: ^tensor, idx: i32) -> prec ---

    @(link_name = "ggml_mul_mat")
    mul_mat :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_mul_mat_set_hint")
    mul_mat_set_hint :: proc(a: ^tensor, hint: op_hint) ---

    @(link_name = "ggml_mul_mat_id")
    mul_mat_id :: proc(ctx: ^context_, as: [^]tensor, b: ^tensor, ids: [^]tensor) -> ^tensor ---

    @(link_name = "ggml_out_prod")
    out_prod :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_scale")
    scale :: proc(ctx: ^context_, a: ^tensor, s: f32) -> ^tensor ---

    @(link_name = "ggml_scale_inplace")
    scale_inplace :: proc(ctx: ^context_, a: ^tensor, s: f32) -> ^tensor ---

    @(link_name = "ggml_scale_bias")
    scale_bias :: proc(ctx: ^context_, a: ^tensor, s: f32, b: f32) -> ^tensor ---

    @(link_name = "ggml_scale_bias_inplace")
    scale_bias_inplace :: proc(ctx: ^context_, a: ^tensor, s: f32, b: f32) -> ^tensor ---

    @(link_name = "ggml_set")
    set :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, nb1: uint, nb2: uint, nb3: uint, offset: uint) -> ^tensor ---

    @(link_name = "ggml_set_inplace")
    set_inplace :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, nb1: uint, nb2: uint, nb3: uint, offset: uint) -> ^tensor ---

    @(link_name = "ggml_set_1d")
    set_1d :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, offset: uint) -> ^tensor ---

    @(link_name = "ggml_set_1d_inplace")
    set_1d_inplace :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, offset: uint) -> ^tensor ---

    @(link_name = "ggml_set_2d")
    set_2d :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, nb1: uint, offset: uint) -> ^tensor ---

    @(link_name = "ggml_set_2d_inplace")
    set_2d_inplace :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, nb1: uint, offset: uint) -> ^tensor ---

    @(link_name = "ggml_cpy")
    cpy :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_cast")
    cast_ :: proc(ctx: ^context_, a: ^tensor, type_p: type) -> ^tensor ---

    @(link_name = "ggml_cont")
    cont :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_cont_1d")
    cont_1d :: proc(ctx: ^context_, a: ^tensor, ne0: i64) -> ^tensor ---

    @(link_name = "ggml_cont_2d")
    cont_2d :: proc(ctx: ^context_, a: ^tensor, ne0: i64, ne1: i64) -> ^tensor ---

    @(link_name = "ggml_cont_3d")
    cont_3d :: proc(ctx: ^context_, a: ^tensor, ne0: i64, ne1: i64, ne2: i64) -> ^tensor ---

    @(link_name = "ggml_cont_4d")
    cont_4d :: proc(ctx: ^context_, a: ^tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64) -> ^tensor ---

    @(link_name = "ggml_reshape")
    reshape :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_reshape_1d")
    reshape_1d :: proc(ctx: ^context_, a: ^tensor, ne0: i64) -> ^tensor ---

    @(link_name = "ggml_reshape_2d")
    reshape_2d :: proc(ctx: ^context_, a: ^tensor, ne0: i64, ne1: i64) -> ^tensor ---

    @(link_name = "ggml_reshape_3d")
    reshape_3d :: proc(ctx: ^context_, a: ^tensor, ne0: i64, ne1: i64, ne2: i64) -> ^tensor ---

    @(link_name = "ggml_reshape_4d")
    reshape_4d :: proc(ctx: ^context_, a: ^tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64) -> ^tensor ---

    @(link_name = "ggml_view_1d")
    view_1d :: proc(ctx: ^context_, a: ^tensor, ne0: i64, offset: uint) -> ^tensor ---

    @(link_name = "ggml_view_2d")
    view_2d :: proc(ctx: ^context_, a: ^tensor, ne0: i64, ne1: i64, nb1: uint, offset: uint) -> ^tensor ---

    @(link_name = "ggml_view_3d")
    view_3d :: proc(ctx: ^context_, a: ^tensor, ne0: i64, ne1: i64, ne2: i64, nb1: uint, nb2: uint, offset: uint) -> ^tensor ---

    @(link_name = "ggml_view_4d")
    view_4d :: proc(ctx: ^context_, a: ^tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64, nb1: uint, nb2: uint, nb3: uint, offset: uint) -> ^tensor ---

    @(link_name = "ggml_permute")
    permute :: proc(ctx: ^context_, a: ^tensor, axis0: i32, axis1: i32, axis2: i32, axis3: i32) -> ^tensor ---

    @(link_name = "ggml_transpose")
    transpose :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_get_rows")
    get_rows :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_get_rows_back")
    get_rows_back :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, c: ^tensor) -> ^tensor ---

    @(link_name = "ggml_set_rows")
    set_rows :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, c: ^tensor) -> ^tensor ---

    @(link_name = "ggml_diag")
    diag :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_clamp")
    clamp :: proc(ctx: ^context_, a: ^tensor, min: f32, max: f32) -> ^tensor ---

    @(link_name = "ggml_clamp_inplace")
    clamp_inplace :: proc(ctx: ^context_, a: ^tensor, min: f32, max: f32) -> ^tensor ---

    @(link_name = "ggml_soft_max")
    soft_max :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_soft_max_inplace")
    soft_max_inplace :: proc(ctx: ^context_, a: ^tensor) -> ^tensor ---

    @(link_name = "ggml_soft_max_ext")
    soft_max_ext :: proc(ctx: ^context_, a: ^tensor, mask: ^tensor, scale: f32, max_bias: f32) -> ^tensor ---

    @(link_name = "ggml_soft_max_ext_inplace")
    soft_max_ext_inplace :: proc(ctx: ^context_, a: ^tensor, mask: ^tensor, scale: f32, max_bias: f32) -> ^tensor ---

    @(link_name = "ggml_soft_max_add_sinks")
    soft_max_add_sinks :: proc(a: ^tensor, sinks: [^]tensor) ---

    @(link_name = "ggml_soft_max_ext_back")
    soft_max_ext_back :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, scale: f32, max_bias: f32) -> ^tensor ---

    @(link_name = "ggml_soft_max_ext_back_inplace")
    soft_max_ext_back_inplace :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, scale: f32, max_bias: f32) -> ^tensor ---

    @(link_name = "ggml_rope")
    rope :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, n_dims: i32, mode: i32) -> ^tensor ---

    @(link_name = "ggml_rope_inplace")
    rope_inplace :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, n_dims: i32, mode: i32) -> ^tensor ---

    @(link_name = "ggml_rope_ext")
    rope_ext :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, c: ^tensor, n_dims: i32, mode: i32, n_ctx_orig: i32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, beta_fast: f32, beta_slow: f32) -> ^tensor ---

    @(link_name = "ggml_rope_multi")
    rope_multi :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, c: ^tensor, n_dims: i32, sections: [4]i32, mode: i32, n_ctx_orig: i32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, beta_fast: f32, beta_slow: f32) -> ^tensor ---

    @(link_name = "ggml_rope_ext_inplace")
    rope_ext_inplace :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, c: ^tensor, n_dims: i32, mode: i32, n_ctx_orig: i32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, beta_fast: f32, beta_slow: f32) -> ^tensor ---

    @(link_name = "ggml_rope_multi_inplace")
    rope_multi_inplace :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, c: ^tensor, n_dims: i32, sections: [4]i32, mode: i32, n_ctx_orig: i32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, beta_fast: f32, beta_slow: f32) -> ^tensor ---

    @(link_name = "ggml_rope_ext_back")
    rope_ext_back :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, c: ^tensor, n_dims: i32, mode: i32, n_ctx_orig: i32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, beta_fast: f32, beta_slow: f32) -> ^tensor ---

    @(link_name = "ggml_rope_multi_back")
    rope_multi_back :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, c: ^tensor, n_dims: i32, sections: [4]i32, mode: i32, n_ctx_orig: i32, freq_base: f32, freq_scale: f32, ext_factor: f32, attn_factor: f32, beta_fast: f32, beta_slow: f32) -> ^tensor ---

    @(link_name = "ggml_rope_set_offset")
    rope_set_offset :: proc(a: ^tensor, n_offs: i32) -> ^tensor ---

    @(link_name = "ggml_rope_set_truncate")
    rope_set_truncate :: proc(a: ^tensor, truncate: b8) -> ^tensor ---

    @(link_name = "ggml_im2col")
    im2col :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, s0: i32, s1: i32, p0: i32, p1: i32, d0: i32, d1: i32, is_2D: b8, dst_type: type) -> ^tensor ---

    @(link_name = "ggml_im2col_back")
    im2col_back :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, ne: ^i64, s0: i32, s1: i32, p0: i32, p1: i32, d0: i32, d1: i32, is_2D: b8) -> ^tensor ---

    @(link_name = "ggml_col2im_1d")
    col2im_1d :: proc(ctx: ^context_, a: ^tensor, s0: i32, oc: i32, p0: i32) -> ^tensor ---

    @(link_name = "ggml_conv_1d")
    conv_1d :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, s0: i32, p0: i32, d0: i32) -> ^tensor ---

    @(link_name = "ggml_conv_1d_ph")
    conv_1d_ph :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, s: i32, d: i32) -> ^tensor ---

    @(link_name = "ggml_conv_1d_dw")
    conv_1d_dw :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, s0: i32, p0: i32, d0: i32) -> ^tensor ---

    @(link_name = "ggml_conv_1d_dw_ph")
    conv_1d_dw_ph :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, s0: i32, d0: i32) -> ^tensor ---

    @(link_name = "ggml_conv_transpose_1d")
    conv_transpose_1d :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, s0: i32, p0: i32, d0: i32) -> ^tensor ---

    @(link_name = "ggml_conv_2d")
    conv_2d :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, s0: i32, s1: i32, p0: i32, p1: i32, d0: i32, d1: i32) -> ^tensor ---

    @(link_name = "ggml_im2col_3d")
    im2col_3d :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, IC: i64, s0: i32, s1: i32, s2: i32, p0: i32, p1: i32, p2: i32, d0: i32, d1: i32, d2: i32, dst_type: type) -> ^tensor ---

    @(link_name = "ggml_conv_3d")
    conv_3d :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, IC: i64, s0: i32, s1: i32, s2: i32, p0: i32, p1: i32, p2: i32, d0: i32, d1: i32, d2: i32) -> ^tensor ---

    @(link_name = "ggml_conv_2d_sk_p0")
    conv_2d_sk_p0 :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_conv_2d_s1_ph")
    conv_2d_s1_ph :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_conv_2d_dw")
    conv_2d_dw :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, s0: i32, s1: i32, p0: i32, p1: i32, d0: i32, d1: i32) -> ^tensor ---

    @(link_name = "ggml_conv_2d_dw_direct")
    conv_2d_dw_direct :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, stride0: i32, stride1: i32, pad0: i32, pad1: i32, dilation0: i32, dilation1: i32) -> ^tensor ---

    @(link_name = "ggml_conv_transpose_2d_p0")
    conv_transpose_2d_p0 :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, stride: i32) -> ^tensor ---

    @(link_name = "ggml_conv_2d_direct")
    conv_2d_direct :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, s0: i32, s1: i32, p0: i32, p1: i32, d0: i32, d1: i32) -> ^tensor ---

    @(link_name = "ggml_conv_3d_direct")
    conv_3d_direct :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, s0: i32, s1: i32, s2: i32, p0: i32, p1: i32, p2: i32, d0: i32, d1: i32, d2: i32, n_channels: i32, n_batch: i32, n_channels_out: i32) -> ^tensor ---

    @(link_name = "ggml_pool_1d")
    pool_1d :: proc(ctx: ^context_, a: ^tensor, op_p: op_pool, k0: i32, s0: i32, p0: i32) -> ^tensor ---

    @(link_name = "ggml_pool_2d")
    pool_2d :: proc(ctx: ^context_, a: ^tensor, op_p: op_pool, k0: i32, k1: i32, s0: i32, s1: i32, p0: f32, p1: f32) -> ^tensor ---

    @(link_name = "ggml_pool_2d_back")
    pool_2d_back :: proc(ctx: ^context_, a: ^tensor, af: ^tensor, op_p: op_pool, k0: i32, k1: i32, s0: i32, s1: i32, p0: f32, p1: f32) -> ^tensor ---

    @(link_name = "ggml_upscale")
    upscale :: proc(ctx: ^context_, a: ^tensor, scale_factor: i32, mode: scale_mode) -> ^tensor ---

    @(link_name = "ggml_interpolate")
    interpolate :: proc(ctx: ^context_, a: ^tensor, ne0: i64, ne1: i64, ne2: i64, ne3: i64, mode: u32) -> ^tensor ---

    @(link_name = "ggml_pad")
    pad :: proc(ctx: ^context_, a: ^tensor, p0: i32, p1: i32, p2: i32, p3: i32) -> ^tensor ---

    @(link_name = "ggml_pad_circular")
    pad_circular :: proc(ctx: ^context_, a: ^tensor, p0: i32, p1: i32, p2: i32, p3: i32) -> ^tensor ---

    @(link_name = "ggml_pad_ext")
    pad_ext :: proc(ctx: ^context_, a: ^tensor, lp0: i32, rp0: i32, lp1: i32, rp1: i32, lp2: i32, rp2: i32, lp3: i32, rp3: i32) -> ^tensor ---

    @(link_name = "ggml_pad_ext_circular")
    pad_ext_circular :: proc(ctx: ^context_, a: ^tensor, lp0: i32, rp0: i32, lp1: i32, rp1: i32, lp2: i32, rp2: i32, lp3: i32, rp3: i32) -> ^tensor ---

    @(link_name = "ggml_pad_reflect_1d")
    pad_reflect_1d :: proc(ctx: ^context_, a: ^tensor, p0: i32, p1: i32) -> ^tensor ---

    @(link_name = "ggml_roll")
    roll :: proc(ctx: ^context_, a: ^tensor, shift0: i32, shift1: i32, shift2: i32, shift3: i32) -> ^tensor ---

    @(link_name = "ggml_tri")
    tri :: proc(ctx: ^context_, a: ^tensor, type_p: tri_type) -> ^tensor ---

    @(link_name = "ggml_fill")
    fill :: proc(ctx: ^context_, a: ^tensor, c: f32) -> ^tensor ---

    @(link_name = "ggml_fill_inplace")
    fill_inplace :: proc(ctx: ^context_, a: ^tensor, c: f32) -> ^tensor ---

    @(link_name = "ggml_timestep_embedding")
    timestep_embedding :: proc(ctx: ^context_, timesteps: [^]tensor, dim: i32, max_period: i32) -> ^tensor ---

    @(link_name = "ggml_argsort")
    argsort :: proc(ctx: ^context_, a: ^tensor, order: sort_order) -> ^tensor ---

    @(link_name = "ggml_argsort_top_k")
    argsort_top_k :: proc(ctx: ^context_, a: ^tensor, k: i32) -> ^tensor ---

    @(link_name = "ggml_top_k")
    top_k :: proc(ctx: ^context_, a: ^tensor, k: i32) -> ^tensor ---

    @(link_name = "ggml_arange")
    arange :: proc(ctx: ^context_, start: f32, stop: f32, step: f32) -> ^tensor ---

    @(link_name = "ggml_flash_attn_ext")
    flash_attn_ext :: proc(ctx: ^context_, q: ^tensor, k: ^tensor, v: ^tensor, mask: ^tensor, scale: f32, max_bias: f32, logit_softcap: f32) -> ^tensor ---

    @(link_name = "ggml_flash_attn_ext_rows")
    flash_attn_ext_rows :: proc(ctx: ^context_, q: ^tensor, k: ^tensor, v: ^tensor, mask: ^tensor, kv_rows: [^]tensor, scale: f32, max_bias: f32, logit_softcap: f32) -> ^tensor ---

    @(link_name = "ggml_flash_attn_ext_get_prec")
    flash_attn_ext_get_prec :: proc(a: ^tensor) -> prec ---

    @(link_name = "ggml_flash_attn_ext_set_n_kv_max")
    flash_attn_ext_set_n_kv_max :: proc(a: ^tensor, n_kv_max: i32) ---

    @(link_name = "ggml_flash_attn_ext_add_sinks")
    flash_attn_ext_add_sinks :: proc(a: ^tensor, sinks: [^]tensor) ---

    @(link_name = "ggml_flash_attn_ext_has_indexed_bias")
    flash_attn_ext_has_indexed_bias :: proc(a: ^tensor) -> b8 ---

    @(link_name = "ggml_flash_attn_ext_add_indexed_bias")
    flash_attn_ext_add_indexed_bias :: proc(a: ^tensor, table: ^tensor, indices: [^]tensor) ---

    @(link_name = "ggml_flash_attn_back")
    flash_attn_back :: proc(ctx: ^context_, q: ^tensor, k: ^tensor, v: ^tensor, d: ^tensor, masked: b8) -> ^tensor ---

    @(link_name = "ggml_ssm_conv")
    ssm_conv :: proc(ctx: ^context_, sx: ^tensor, c: ^tensor) -> ^tensor ---

    @(link_name = "ggml_ssm_scan")
    ssm_scan :: proc(ctx: ^context_, s: ^tensor, x: ^tensor, dt: ^tensor, A: ^tensor, B: ^tensor, C: ^tensor, ids: [^]tensor, K: i64) -> ^tensor ---

    @(link_name = "ggml_win_part")
    win_part :: proc(ctx: ^context_, a: ^tensor, w: i32) -> ^tensor ---

    @(link_name = "ggml_win_unpart")
    win_unpart :: proc(ctx: ^context_, a: ^tensor, w0: i32, h0: i32, w: i32) -> ^tensor ---

    @(link_name = "ggml_unary")
    unary :: proc(ctx: ^context_, a: ^tensor, op_p: unary_op) -> ^tensor ---

    @(link_name = "ggml_unary_inplace")
    unary_inplace :: proc(ctx: ^context_, a: ^tensor, op_p: unary_op) -> ^tensor ---

    @(link_name = "ggml_get_rel_pos")
    get_rel_pos :: proc(ctx: ^context_, a: ^tensor, qh: i32, kh: i32) -> ^tensor ---

    @(link_name = "ggml_add_rel_pos")
    add_rel_pos :: proc(ctx: ^context_, a: ^tensor, pw: ^tensor, ph: ^tensor) -> ^tensor ---

    @(link_name = "ggml_add_rel_pos_inplace")
    add_rel_pos_inplace :: proc(ctx: ^context_, a: ^tensor, pw: ^tensor, ph: ^tensor) -> ^tensor ---

    @(link_name = "ggml_rwkv_wkv6")
    rwkv_wkv6 :: proc(ctx: ^context_, k: ^tensor, v: ^tensor, r: ^tensor, tf: ^tensor, td: ^tensor, state: ^tensor) -> ^tensor ---

    @(link_name = "ggml_gated_linear_attn")
    gated_linear_attn :: proc(ctx: ^context_, k: ^tensor, v: ^tensor, q: ^tensor, g: ^tensor, state: ^tensor, scale: f32) -> ^tensor ---

    @(link_name = "ggml_rwkv_wkv7")
    rwkv_wkv7 :: proc(ctx: ^context_, r: ^tensor, w: ^tensor, k: ^tensor, v: ^tensor, a: ^tensor, b: ^tensor, state: ^tensor) -> ^tensor ---

    @(link_name = "ggml_solve_tri")
    solve_tri :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, left: b8, lower: b8, uni: b8) -> ^tensor ---

    @(link_name = "ggml_gated_delta_net_ext")
    gated_delta_net_ext :: proc(ctx: ^context_, q: ^tensor, k: ^tensor, v: ^tensor, g: ^tensor, beta: ^tensor, state: ^tensor, pend_k: ^tensor, pend_v: ^tensor, pend_gb: ^tensor, n_rep: ^tensor, keep: b8) -> ^tensor ---

    @(link_name = "ggml_gated_delta_net")
    gated_delta_net :: proc(ctx: ^context_, q: ^tensor, k: ^tensor, v: ^tensor, g: ^tensor, beta: ^tensor, state: ^tensor, K: i64) -> ^tensor ---

    @(link_name = "ggml_lightning_indexer")
    lightning_indexer :: proc(ctx: ^context_, q: ^tensor, k: ^tensor, weights: [^]tensor, mask: ^tensor) -> ^tensor ---

    @(link_name = "ggml_dsv4_hc_comb")
    dsv4_hc_comb :: proc(ctx: ^context_, mixes: [^]tensor, scale: ^tensor, base: ^tensor, eps: f32, n_iter: i32) -> ^tensor ---

    @(link_name = "ggml_dsv4_hc_pre")
    dsv4_hc_pre :: proc(ctx: ^context_, x: ^tensor, weights: [^]tensor) -> ^tensor ---

    @(link_name = "ggml_dsv4_hc_pre_gated")
    dsv4_hc_pre_gated :: proc(ctx: ^context_, x: ^tensor, gate: ^tensor, scale: f32) -> ^tensor ---

    @(link_name = "ggml_dsv4_hc_post")
    dsv4_hc_post :: proc(ctx: ^context_, x: ^tensor, residual: ^tensor, post: ^tensor, comb: ^tensor) -> ^tensor ---

    @(link_name = "ggml_top_k_mask")
    top_k_mask :: proc(ctx: ^context_, mask: ^tensor, top_k: ^tensor, score: ^tensor, blocks: [^]tensor, extra: ^tensor) -> ^tensor ---

    @(link_name = "ggml_map_custom1")
    map_custom1 :: proc(ctx: ^context_, a: ^tensor, fun: custom1_op_t, n_tasks: i32, userdata: rawptr) -> ^tensor ---

    @(link_name = "ggml_map_custom1_inplace")
    map_custom1_inplace :: proc(ctx: ^context_, a: ^tensor, fun: custom1_op_t, n_tasks: i32, userdata: rawptr) -> ^tensor ---

    @(link_name = "ggml_map_custom2")
    map_custom2 :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, fun: custom2_op_t, n_tasks: i32, userdata: rawptr) -> ^tensor ---

    @(link_name = "ggml_map_custom2_inplace")
    map_custom2_inplace :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, fun: custom2_op_t, n_tasks: i32, userdata: rawptr) -> ^tensor ---

    @(link_name = "ggml_map_custom3")
    map_custom3 :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, c: ^tensor, fun: custom3_op_t, n_tasks: i32, userdata: rawptr) -> ^tensor ---

    @(link_name = "ggml_map_custom3_inplace")
    map_custom3_inplace :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, c: ^tensor, fun: custom3_op_t, n_tasks: i32, userdata: rawptr) -> ^tensor ---

    @(link_name = "ggml_custom_4d")
    custom_4d :: proc(ctx: ^context_, type_p: type, ne0: i64, ne1: i64, ne2: i64, ne3: i64, args: [^]^tensor, n_args: i32, fun: custom_op_t, n_tasks: i32, userdata: rawptr) -> ^tensor ---

    @(link_name = "ggml_custom_inplace")
    custom_inplace :: proc(ctx: ^context_, a: ^tensor, args: [^]^tensor, n_args: i32, fun: custom_op_t, n_tasks: i32, userdata: rawptr) -> ^tensor ---

    @(link_name = "ggml_sleep")
    sleep :: proc(ctx: ^context_, a: ^tensor, us: i32) -> ^tensor ---

    @(link_name = "ggml_cross_entropy_loss")
    cross_entropy_loss :: proc(ctx: ^context_, a: ^tensor, b: ^tensor) -> ^tensor ---

    @(link_name = "ggml_cross_entropy_loss_back")
    cross_entropy_loss_back :: proc(ctx: ^context_, a: ^tensor, b: ^tensor, c: ^tensor) -> ^tensor ---

    @(link_name = "ggml_opt_step_adamw")
    opt_step_adamw :: proc(ctx: ^context_, a: ^tensor, grad: ^tensor, m: ^tensor, v: ^tensor, adamw_params: [^]tensor) -> ^tensor ---

    @(link_name = "ggml_opt_step_sgd")
    opt_step_sgd :: proc(ctx: ^context_, a: ^tensor, grad: ^tensor, sgd_params: [^]tensor) -> ^tensor ---

    @(link_name = "ggml_build_forward_select")
    build_forward_select :: proc(cgraph_p: ^cgraph, tensors: [^]^tensor, n_tensors: i32, idx: i32) -> ^tensor ---

    @(link_name = "ggml_build_forward_expand")
    build_forward_expand :: proc(cgraph_p: ^cgraph, tensor_p: ^tensor) ---

    @(link_name = "ggml_build_forward_order")
    build_forward_order :: proc(cgraph_p: ^cgraph, tensor_p: ^tensor) ---

    @(link_name = "ggml_build_backward_expand")
    build_backward_expand :: proc(ctx: ^context_, cgraph_p: ^cgraph, grad_accs: [^]^tensor) ---

    @(link_name = "ggml_new_graph")
    new_graph :: proc(ctx: ^context_) -> ^cgraph ---

    @(link_name = "ggml_new_graph_custom")
    new_graph_custom :: proc(ctx: ^context_, size: uint, grads: b8) -> ^cgraph ---

    @(link_name = "ggml_graph_dup")
    graph_dup :: proc(ctx: ^context_, cgraph_p: ^cgraph, force_grads: b8) -> ^cgraph ---

    @(link_name = "ggml_graph_cpy")
    graph_cpy :: proc(src: ^cgraph, dst: ^cgraph) ---

    @(link_name = "ggml_graph_reset")
    graph_reset :: proc(cgraph_p: ^cgraph) ---

    @(link_name = "ggml_graph_clear")
    graph_clear :: proc(cgraph_p: ^cgraph) ---

    @(link_name = "ggml_graph_size")
    graph_size :: proc(cgraph_p: ^cgraph) -> i32 ---

    @(link_name = "ggml_graph_node")
    graph_node :: proc(cgraph_p: ^cgraph, i: i32) -> ^tensor ---

    @(link_name = "ggml_graph_nodes")
    graph_nodes :: proc(cgraph_p: ^cgraph) -> ^^tensor ---

    @(link_name = "ggml_graph_n_nodes")
    graph_n_nodes :: proc(cgraph_p: ^cgraph) -> i32 ---

    @(link_name = "ggml_graph_add_node")
    graph_add_node :: proc(cgraph_p: ^cgraph, tensor_p: ^tensor) ---

    @(link_name = "ggml_graph_overhead")
    graph_overhead :: proc() -> uint ---

    @(link_name = "ggml_graph_overhead_custom")
    graph_overhead_custom :: proc(size: uint, grads: b8) -> uint ---

    @(link_name = "ggml_graph_get_tensor")
    graph_get_tensor :: proc(cgraph_p: ^cgraph, name: cstring) -> ^tensor ---

    @(link_name = "ggml_graph_get_grad")
    graph_get_grad :: proc(cgraph_p: ^cgraph, node: ^tensor) -> ^tensor ---

    @(link_name = "ggml_graph_get_grad_acc")
    graph_get_grad_acc :: proc(cgraph_p: ^cgraph, node: ^tensor) -> ^tensor ---

    @(link_name = "ggml_graph_print")
    graph_print :: proc(cgraph_p: ^cgraph) ---

    @(link_name = "ggml_graph_dump_dot")
    graph_dump_dot :: proc(gb: ^cgraph, cgraph_p: ^cgraph, filename: cstring) ---

    @(link_name = "ggml_log_get")
    log_get :: proc(log_callback_p: ^log_callback, user_data: ^rawptr) ---

    @(link_name = "ggml_log_set")
    log_set :: proc(log_callback_p: log_callback, user_data: rawptr) ---

    @(link_name = "ggml_set_zero")
    set_zero :: proc(tensor_p: ^tensor) -> ^tensor ---

    @(link_name = "ggml_quantize_init")
    quantize_init :: proc(type_p: type) ---

    @(link_name = "ggml_quantize_free")
    quantize_free :: proc() ---

    @(link_name = "ggml_quantize_requires_imatrix")
    quantize_requires_imatrix :: proc(type_p: type) -> b8 ---

    @(link_name = "ggml_quantize_chunk")
    quantize_chunk :: proc(type_p: type, src: ^f32, dst: rawptr, start: i64, nrows: i64, n_per_row: i64, imatrix: ^f32) -> uint ---

    @(link_name = "ggml_get_type_traits")
    get_type_traits :: proc(type_p: type) -> ^type_traits ---

    @(link_name = "ggml_threadpool_params_default")
    threadpool_params_default :: proc(n_threads: i32) -> threadpool_params ---

    @(link_name = "ggml_threadpool_params_init")
    threadpool_params_init :: proc(p: ^threadpool_params, n_threads: i32) ---

    @(link_name = "ggml_threadpool_params_match")
    threadpool_params_match :: proc(p0: ^threadpool_params, p1: ^threadpool_params) -> b8 ---

    @(link_name = "ggml_backend_buft_name")
    backend_buft_name :: proc(buft: backend_buffer_type_t) -> cstring ---

    @(link_name = "ggml_backend_buft_alloc_buffer")
    backend_buft_alloc_buffer :: proc(buft: backend_buffer_type_t, size: uint) -> backend_buffer_t ---

    @(link_name = "ggml_backend_buft_alloc_buffer_n")
    backend_buft_alloc_buffer_n :: proc(buft: backend_buffer_type_t, tensors: [^]^tensor, n_tensors: i32) -> backend_buffer_t ---

    @(link_name = "ggml_backend_buft_get_alignment")
    backend_buft_get_alignment :: proc(buft: backend_buffer_type_t) -> uint ---

    @(link_name = "ggml_backend_buft_get_max_size")
    backend_buft_get_max_size :: proc(buft: backend_buffer_type_t) -> uint ---

    @(link_name = "ggml_backend_buft_get_alloc_size")
    backend_buft_get_alloc_size :: proc(buft: backend_buffer_type_t, tensor_p: ^tensor) -> uint ---

    @(link_name = "ggml_backend_buft_get_alloc_size_n")
    backend_buft_get_alloc_size_n :: proc(buft: backend_buffer_type_t, tensors: [^]^tensor, n_tensors: i32) -> uint ---

    @(link_name = "ggml_backend_buft_is_host")
    backend_buft_is_host :: proc(buft: backend_buffer_type_t) -> b8 ---

    @(link_name = "ggml_backend_buft_get_device")
    backend_buft_get_device :: proc(buft: backend_buffer_type_t) -> backend_dev_t ---

    @(link_name = "ggml_backend_buffer_name")
    backend_buffer_name :: proc(buffer: backend_buffer_t) -> cstring ---

    @(link_name = "ggml_backend_buffer_free")
    backend_buffer_free :: proc(buffer: backend_buffer_t) ---

    @(link_name = "ggml_backend_buffer_get_base")
    backend_buffer_get_base :: proc(buffer: backend_buffer_t) -> rawptr ---

    @(link_name = "ggml_backend_buffer_get_size")
    backend_buffer_get_size :: proc(buffer: backend_buffer_t) -> uint ---

    @(link_name = "ggml_backend_buffer_init_tensor")
    backend_buffer_init_tensor :: proc(buffer: backend_buffer_t, tensor_p: ^tensor) -> status ---

    @(link_name = "ggml_backend_buffer_get_alignment")
    backend_buffer_get_alignment :: proc(buffer: backend_buffer_t) -> uint ---

    @(link_name = "ggml_backend_buffer_get_max_size")
    backend_buffer_get_max_size :: proc(buffer: backend_buffer_t) -> uint ---

    @(link_name = "ggml_backend_buffer_get_alloc_size")
    backend_buffer_get_alloc_size :: proc(buffer: backend_buffer_t, tensor_p: ^tensor) -> uint ---

    @(link_name = "ggml_backend_buffer_clear")
    backend_buffer_clear :: proc(buffer: backend_buffer_t, value: u8) ---

    @(link_name = "ggml_backend_buffer_is_host")
    backend_buffer_is_host :: proc(buffer: backend_buffer_t) -> b8 ---

    @(link_name = "ggml_backend_buffer_set_usage")
    backend_buffer_set_usage :: proc(buffer: backend_buffer_t, usage: backend_buffer_usage) ---

    @(link_name = "ggml_backend_buffer_get_usage")
    backend_buffer_get_usage :: proc(buffer: backend_buffer_t) -> backend_buffer_usage ---

    @(link_name = "ggml_backend_buffer_get_type")
    backend_buffer_get_type :: proc(buffer: backend_buffer_t) -> backend_buffer_type_t ---

    @(link_name = "ggml_backend_buffer_reset")
    backend_buffer_reset :: proc(buffer: backend_buffer_t) ---

    @(link_name = "ggml_backend_tensor_copy")
    backend_tensor_copy :: proc(src: ^tensor, dst: ^tensor) ---

    @(link_name = "ggml_backend_tensor_copy_n")
    backend_tensor_copy_n :: proc(srcs: [^]^tensor, dsts: [^]^tensor, n_tensors: uint) ---

    @(link_name = "ggml_backend_guid")
    backend_guid :: proc(backend_p: backend_t) -> guid_t ---

    @(link_name = "ggml_backend_name")
    backend_name :: proc(backend_p: backend_t) -> cstring ---

    @(link_name = "ggml_backend_free")
    backend_free :: proc(backend_p: backend_t) ---

    @(link_name = "ggml_backend_get_default_buffer_type")
    backend_get_default_buffer_type :: proc(backend_p: backend_t) -> backend_buffer_type_t ---

    @(link_name = "ggml_backend_alloc_buffer")
    backend_alloc_buffer :: proc(backend_p: backend_t, size: uint) -> backend_buffer_t ---

    @(link_name = "ggml_backend_get_alignment")
    backend_get_alignment :: proc(backend_p: backend_t) -> uint ---

    @(link_name = "ggml_backend_get_max_size")
    backend_get_max_size :: proc(backend_p: backend_t) -> uint ---

    @(link_name = "ggml_backend_tensor_set_async")
    backend_tensor_set_async :: proc(backend_p: backend_t, tensor_p: ^tensor, data: rawptr, offset: uint, size: uint) ---

    @(link_name = "ggml_backend_tensor_get_async")
    backend_tensor_get_async :: proc(backend_p: backend_t, tensor_p: ^tensor, data: rawptr, offset: uint, size: uint) ---

    @(link_name = "ggml_backend_tensor_set_2d_async")
    backend_tensor_set_2d_async :: proc(backend_p: backend_t, tensor_p: ^tensor, data: rawptr, offset: uint, size: uint, n_copies: uint, stride_tensor: uint, stride_data: uint) ---

    @(link_name = "ggml_backend_tensor_get_2d_async")
    backend_tensor_get_2d_async :: proc(backend_p: backend_t, tensor_p: ^tensor, data: rawptr, offset: uint, size: uint, n_copies: uint, stride_tensor: uint, stride_data: uint) ---

    @(link_name = "ggml_backend_tensor_set")
    backend_tensor_set :: proc(tensor_p: ^tensor, data: rawptr, offset: uint, size: uint) ---

    @(link_name = "ggml_backend_tensor_get")
    backend_tensor_get :: proc(tensor_p: ^tensor, data: rawptr, offset: uint, size: uint) ---

    @(link_name = "ggml_backend_tensor_set_2d")
    backend_tensor_set_2d :: proc(tensor_p: ^tensor, data: rawptr, offset: uint, size: uint, n_copies: uint, stride_tensor: uint, stride_data: uint) ---

    @(link_name = "ggml_backend_tensor_get_2d")
    backend_tensor_get_2d :: proc(tensor_p: ^tensor, data: rawptr, offset: uint, size: uint, n_copies: uint, stride_tensor: uint, stride_data: uint) ---

    @(link_name = "ggml_backend_tensor_set_n")
    backend_tensor_set_n :: proc(tensors: [^]^tensor, data: rawptr, offsets: [^]uint, sizes: [^]uint, data_offsets: [^]uint, n_tensors: uint) ---

    @(link_name = "ggml_backend_tensor_get_n")
    backend_tensor_get_n :: proc(tensors: [^]^tensor, data: rawptr, offsets: [^]uint, sizes: [^]uint, data_offsets: [^]uint, n_tensors: uint) ---

    @(link_name = "ggml_backend_tensor_memset")
    backend_tensor_memset :: proc(tensor_p: ^tensor, value: u8, offset: uint, size: uint) ---

    @(link_name = "ggml_backend_synchronize")
    backend_synchronize :: proc(backend_p: backend_t) ---

    @(link_name = "ggml_backend_graph_plan_create")
    backend_graph_plan_create :: proc(backend_p: backend_t, cgraph_p: ^cgraph) -> backend_graph_plan_t ---

    @(link_name = "ggml_backend_graph_plan_free")
    backend_graph_plan_free :: proc(backend_p: backend_t, plan: backend_graph_plan_t) ---

    @(link_name = "ggml_backend_graph_plan_compute")
    backend_graph_plan_compute :: proc(backend_p: backend_t, plan: backend_graph_plan_t) -> status ---

    @(link_name = "ggml_backend_graph_compute")
    backend_graph_compute :: proc(backend_p: backend_t, cgraph_p: ^cgraph) -> status ---

    @(link_name = "ggml_backend_graph_compute_async")
    backend_graph_compute_async :: proc(backend_p: backend_t, cgraph_p: ^cgraph) -> status ---

    @(link_name = "ggml_backend_supports_op")
    backend_supports_op :: proc(backend_p: backend_t, op_p: ^tensor) -> b8 ---

    @(link_name = "ggml_backend_supports_buft")
    backend_supports_buft :: proc(backend_p: backend_t, buft: backend_buffer_type_t) -> b8 ---

    @(link_name = "ggml_backend_offload_op")
    backend_offload_op :: proc(backend_p: backend_t, op_p: ^tensor) -> b8 ---

    @(link_name = "ggml_backend_tensor_copy_async")
    backend_tensor_copy_async :: proc(backend_src: backend_t, backend_dst: backend_t, src: ^tensor, dst: ^tensor) ---

    @(link_name = "ggml_backend_get_device")
    backend_get_device :: proc(backend_p: backend_t) -> backend_dev_t ---

    @(link_name = "ggml_backend_event_new")
    backend_event_new :: proc(device: backend_dev_t) -> backend_event_t ---

    @(link_name = "ggml_backend_event_free")
    backend_event_free :: proc(event: backend_event_t) ---

    @(link_name = "ggml_backend_event_record")
    backend_event_record :: proc(event: backend_event_t, backend_p: backend_t) ---

    @(link_name = "ggml_backend_event_synchronize")
    backend_event_synchronize :: proc(event: backend_event_t) ---

    @(link_name = "ggml_backend_event_wait")
    backend_event_wait :: proc(backend_p: backend_t, event: backend_event_t) ---

    @(link_name = "ggml_backend_dev_name")
    backend_dev_name :: proc(device: backend_dev_t) -> cstring ---

    @(link_name = "ggml_backend_dev_description")
    backend_dev_description :: proc(device: backend_dev_t) -> cstring ---

    @(link_name = "ggml_backend_dev_memory")
    backend_dev_memory :: proc(device: backend_dev_t, free: ^uint, total: ^uint) ---

    @(link_name = "ggml_backend_dev_type")
    backend_dev_type_f :: proc(device: backend_dev_t) -> backend_dev_type ---

    @(link_name = "ggml_backend_dev_get_props")
    backend_dev_get_props :: proc(device: backend_dev_t, props: [^]backend_dev_props) ---

    @(link_name = "ggml_backend_dev_backend_reg")
    backend_dev_backend_reg :: proc(device: backend_dev_t) -> backend_reg_t ---

    @(link_name = "ggml_backend_dev_init")
    backend_dev_init :: proc(device: backend_dev_t, params: cstring) -> backend_t ---

    @(link_name = "ggml_backend_dev_buffer_type")
    backend_dev_buffer_type :: proc(device: backend_dev_t) -> backend_buffer_type_t ---

    @(link_name = "ggml_backend_dev_host_buffer_type")
    backend_dev_host_buffer_type :: proc(device: backend_dev_t) -> backend_buffer_type_t ---

    @(link_name = "ggml_backend_dev_buffer_from_host_ptr")
    backend_dev_buffer_from_host_ptr :: proc(device: backend_dev_t, ptr: rawptr, size: uint, max_tensor_size: uint) -> backend_buffer_t ---

    @(link_name = "ggml_backend_dev_supports_op")
    backend_dev_supports_op :: proc(device: backend_dev_t, op_p: ^tensor) -> b8 ---

    @(link_name = "ggml_backend_dev_supports_buft")
    backend_dev_supports_buft :: proc(device: backend_dev_t, buft: backend_buffer_type_t) -> b8 ---

    @(link_name = "ggml_backend_dev_offload_op")
    backend_dev_offload_op :: proc(device: backend_dev_t, op_p: ^tensor) -> b8 ---

    @(link_name = "ggml_backend_reg_name")
    backend_reg_name :: proc(reg: backend_reg_t) -> cstring ---

    @(link_name = "ggml_backend_reg_dev_count")
    backend_reg_dev_count :: proc(reg: backend_reg_t) -> uint ---

    @(link_name = "ggml_backend_reg_dev_get")
    backend_reg_dev_get :: proc(reg: backend_reg_t, index: uint) -> backend_dev_t ---

    @(link_name = "ggml_backend_reg_get_proc_address")
    backend_reg_get_proc_address :: proc(reg: backend_reg_t, name: cstring) -> rawptr ---

    @(link_name = "ggml_backend_register")
    backend_register :: proc(reg: backend_reg_t) ---

    @(link_name = "ggml_backend_device_register")
    backend_device_register :: proc(device: backend_dev_t) ---

    @(link_name = "ggml_backend_reg_count")
    backend_reg_count :: proc() -> uint ---

    @(link_name = "ggml_backend_reg_get")
    backend_reg_get :: proc(index: uint) -> backend_reg_t ---

    @(link_name = "ggml_backend_reg_by_name")
    backend_reg_by_name :: proc(name: cstring) -> backend_reg_t ---

    @(link_name = "ggml_backend_dev_count")
    backend_dev_count :: proc() -> uint ---

    @(link_name = "ggml_backend_dev_get")
    backend_dev_get :: proc(index: uint) -> backend_dev_t ---

    @(link_name = "ggml_backend_dev_by_name")
    backend_dev_by_name :: proc(name: cstring) -> backend_dev_t ---

    @(link_name = "ggml_backend_dev_by_type")
    backend_dev_by_type :: proc(type_p: backend_dev_type) -> backend_dev_t ---

    @(link_name = "ggml_backend_init_by_name")
    backend_init_by_name :: proc(name: cstring, params: cstring) -> backend_t ---

    @(link_name = "ggml_backend_init_by_type")
    backend_init_by_type :: proc(type_p: backend_dev_type, params: cstring) -> backend_t ---

    @(link_name = "ggml_backend_init_best")
    backend_init_best :: proc() -> backend_t ---

    @(link_name = "ggml_backend_load")
    backend_load :: proc(path: cstring) -> backend_reg_t ---

    @(link_name = "ggml_backend_unload")
    backend_unload :: proc(reg: backend_reg_t) ---

    @(link_name = "ggml_backend_load_all")
    backend_load_all :: proc() ---

    @(link_name = "ggml_backend_load_all_from_path")
    backend_load_all_from_path :: proc(dir_path: cstring) ---

    @(link_name = "ggml_backend_sched_new")
    backend_sched_new :: proc(backends: [^]backend_t, bufts: [^]backend_buffer_type_t, n_backends: i32, graph_size: uint, parallel: b8, op_offload: b8) -> backend_sched_t ---

    @(link_name = "ggml_backend_sched_free")
    backend_sched_free :: proc(sched: backend_sched_t) ---

    @(link_name = "ggml_backend_sched_reserve_size")
    backend_sched_reserve_size :: proc(sched: backend_sched_t, measure_graph: ^cgraph, sizes: [^]uint) ---

    @(link_name = "ggml_backend_sched_reserve")
    backend_sched_reserve :: proc(sched: backend_sched_t, measure_graph: ^cgraph) -> b8 ---

    @(link_name = "ggml_backend_sched_get_n_backends")
    backend_sched_get_n_backends :: proc(sched: backend_sched_t) -> i32 ---

    @(link_name = "ggml_backend_sched_get_backend")
    backend_sched_get_backend :: proc(sched: backend_sched_t, i: i32) -> backend_t ---

    @(link_name = "ggml_backend_sched_get_n_splits")
    backend_sched_get_n_splits :: proc(sched: backend_sched_t) -> i32 ---

    @(link_name = "ggml_backend_sched_get_n_copies")
    backend_sched_get_n_copies :: proc(sched: backend_sched_t) -> i32 ---

    @(link_name = "ggml_backend_sched_get_buffer_type")
    backend_sched_get_buffer_type :: proc(sched: backend_sched_t, backend_p: backend_t) -> backend_buffer_type_t ---

    @(link_name = "ggml_backend_sched_get_buffer_size")
    backend_sched_get_buffer_size :: proc(sched: backend_sched_t, backend_p: backend_t) -> uint ---

    @(link_name = "ggml_backend_sched_set_tensor_backend")
    backend_sched_set_tensor_backend :: proc(sched: backend_sched_t, node: ^tensor, backend_p: backend_t) ---

    @(link_name = "ggml_backend_sched_get_tensor_backend")
    backend_sched_get_tensor_backend :: proc(sched: backend_sched_t, node: ^tensor) -> backend_t ---

    @(link_name = "ggml_backend_sched_split_graph")
    backend_sched_split_graph :: proc(sched: backend_sched_t, graph: ^cgraph) ---

    @(link_name = "ggml_backend_sched_alloc_graph")
    backend_sched_alloc_graph :: proc(sched: backend_sched_t, graph: ^cgraph) -> b8 ---

    @(link_name = "ggml_backend_sched_graph_compute")
    backend_sched_graph_compute :: proc(sched: backend_sched_t, graph: ^cgraph) -> status ---

    @(link_name = "ggml_backend_sched_graph_compute_async")
    backend_sched_graph_compute_async :: proc(sched: backend_sched_t, graph: ^cgraph) -> status ---

    @(link_name = "ggml_backend_sched_synchronize")
    backend_sched_synchronize :: proc(sched: backend_sched_t) ---

    @(link_name = "ggml_backend_sched_reset")
    backend_sched_reset :: proc(sched: backend_sched_t) ---

    @(link_name = "ggml_backend_sched_set_eval_callback")
    backend_sched_set_eval_callback :: proc(sched: backend_sched_t, callback: backend_sched_eval_callback, user_data: rawptr) ---

    @(link_name = "ggml_backend_sched_set_copy_callback")
    backend_sched_set_copy_callback :: proc(sched: backend_sched_t, callback: backend_sched_copy_callback, user_data: rawptr) ---

    @(link_name = "ggml_backend_sched_set_realloc_callback")
    backend_sched_set_realloc_callback :: proc(sched: backend_sched_t, callback: backend_sched_realloc_callback, user_data: rawptr) ---

    @(link_name = "ggml_backend_meta_split_axis_name")
    backend_meta_split_axis_name :: proc(split_axis: backend_meta_split_axis) -> cstring ---

    @(link_name = "ggml_backend_meta_device")
    backend_meta_device :: proc(devs: [^]backend_dev_t, n_devs: uint, get_split_state: backend_meta_get_split_state_t, get_split_state_ud: rawptr) -> backend_dev_t ---

    @(link_name = "ggml_backend_graph_copy")
    backend_graph_copy_f :: proc(backend_p: backend_t, graph: ^cgraph) -> backend_graph_copy ---

    @(link_name = "ggml_backend_graph_copy_free")
    backend_graph_copy_free :: proc(copy: backend_graph_copy) ---

    @(link_name = "ggml_backend_compare_graph_backend")
    backend_compare_graph_backend :: proc(backend1: backend_t, backend2: backend_t, graph: ^cgraph, callback: backend_eval_callback, user_data: rawptr, test_nodes: [^]^tensor, num_test_nodes: uint) -> b8 ---

    @(link_name = "ggml_backend_tensor_alloc")
    backend_tensor_alloc :: proc(buffer: backend_buffer_t, tensor_p: ^tensor, addr: rawptr) -> status ---

    @(link_name = "ggml_backend_view_init")
    backend_view_init :: proc(tensor_p: ^tensor) -> status ---

    @(link_name = "ggml_backend_cpu_buffer_from_ptr")
    backend_cpu_buffer_from_ptr :: proc(ptr: rawptr, size: uint) -> backend_buffer_t ---

    @(link_name = "ggml_backend_cpu_buffer_type")
    backend_cpu_buffer_type :: proc() -> backend_buffer_type_t ---

}

when (ODIN_OS == .Linux) {

when (ODIN_OS == .Linux) {
    foreign import ggml_runic { "../common_libs/linux/libggml.a", "system:stdc++", "system:vulkan", "system:gomp", "../common_libs/linux/libggml-base.a", "../common_libs/linux/libggml-cpu.a", "../common_libs/linux/libggml-vulkan.a", "../common_libs/linux/libllama.a", "../common_libs/linux/libllama-common.a", "../common_libs/linux/libmtmd.a" }
} 

}

when (ODIN_OS == .Windows) {

when (ODIN_OS == .Windows) {
    foreign import ggml_runic { "../common_libs/windows/ggml.lib", "system:ucrt.lib", "system:advapi32.lib", "system:vulkan-1.lib", "../common_libs/windows/ggml-base.lib", "../common_libs/windows/ggml-cpu.lib", "../common_libs/windows/ggml-vulkan.lib", "../common_libs/windows/llama.lib", "../common_libs/windows/llama-common.lib", "../common_libs/windows/mtmd.lib" }
} 

}

