#+build linux amd64, windows amd64
package gguf

import "../ggml"

MAGIC :: "GGUF"
VERSION :: 3
KEY_GENERAL_ALIGNMENT :: "general.alignment"
DEFAULT_ALIGNMENT :: 32

type :: enum u32 {TYPE_UINT8 = 0, TYPE_INT8 = 1, TYPE_UINT16 = 2, TYPE_INT16 = 3, TYPE_UINT32 = 4, TYPE_INT32 = 5, TYPE_FLOAT32 = 6, TYPE_BOOL = 7, TYPE_STRING = 8, TYPE_ARRAY = 9, TYPE_UINT64 = 10, TYPE_INT64 = 11, TYPE_FLOAT64 = 12, TYPE_COUNT = 13 }
init_params :: struct {
    no_alloc: b8,
    ctx: ^^ggml.context_,
}
reader_callback_t :: #type proc "c" (userdata: rawptr, output: rawptr, offset: u64, len: uint) -> uint
context_ :: struct #packed {}

@(default_calling_convention = "c")
foreign gguf_runic {
    @(link_name = "gguf_init_empty")
    init_empty :: proc() -> ^context_ ---

    @(link_name = "gguf_init_from_file_ptr")
    init_from_file_ptr :: proc(file: ^i32, params: init_params) -> ^context_ ---

    @(link_name = "gguf_init_from_file")
    init_from_file :: proc(fname: cstring, params: init_params) -> ^context_ ---

    @(link_name = "gguf_init_from_buffer")
    init_from_buffer :: proc(data: rawptr, size: uint, params: init_params) -> ^context_ ---

    @(link_name = "gguf_init_from_callback")
    init_from_callback :: proc(callback: reader_callback_t, userdata: rawptr, max_chunk_read: uint, max_expected_size: u64, params: init_params) -> ^context_ ---

    @(link_name = "gguf_free")
    free :: proc(ctx: ^context_) ---

    @(link_name = "gguf_type_name")
    type_name :: proc(type_p: type) -> cstring ---

    @(link_name = "gguf_get_version")
    get_version :: proc(ctx: ^context_) -> u32 ---

    @(link_name = "gguf_get_alignment")
    get_alignment :: proc(ctx: ^context_) -> uint ---

    @(link_name = "gguf_get_data_offset")
    get_data_offset :: proc(ctx: ^context_) -> uint ---

    @(link_name = "gguf_get_n_kv")
    get_n_kv :: proc(ctx: ^context_) -> i64 ---

    @(link_name = "gguf_find_key")
    find_key :: proc(ctx: ^context_, key: cstring) -> i64 ---

    @(link_name = "gguf_get_key")
    get_key :: proc(ctx: ^context_, key_id: i64) -> cstring ---

    @(link_name = "gguf_get_kv_type")
    get_kv_type :: proc(ctx: ^context_, key_id: i64) -> type ---

    @(link_name = "gguf_get_arr_type")
    get_arr_type :: proc(ctx: ^context_, key_id: i64) -> type ---

    @(link_name = "gguf_get_val_u8")
    get_val_u8 :: proc(ctx: ^context_, key_id: i64) -> u8 ---

    @(link_name = "gguf_get_val_i8")
    get_val_i8 :: proc(ctx: ^context_, key_id: i64) -> i8 ---

    @(link_name = "gguf_get_val_u16")
    get_val_u16 :: proc(ctx: ^context_, key_id: i64) -> u16 ---

    @(link_name = "gguf_get_val_i16")
    get_val_i16 :: proc(ctx: ^context_, key_id: i64) -> i16 ---

    @(link_name = "gguf_get_val_u32")
    get_val_u32 :: proc(ctx: ^context_, key_id: i64) -> u32 ---

    @(link_name = "gguf_get_val_i32")
    get_val_i32 :: proc(ctx: ^context_, key_id: i64) -> i32 ---

    @(link_name = "gguf_get_val_f32")
    get_val_f32 :: proc(ctx: ^context_, key_id: i64) -> f32 ---

    @(link_name = "gguf_get_val_u64")
    get_val_u64 :: proc(ctx: ^context_, key_id: i64) -> u64 ---

    @(link_name = "gguf_get_val_i64")
    get_val_i64 :: proc(ctx: ^context_, key_id: i64) -> i64 ---

    @(link_name = "gguf_get_val_f64")
    get_val_f64 :: proc(ctx: ^context_, key_id: i64) -> f64 ---

    @(link_name = "gguf_get_val_bool")
    get_val_bool :: proc(ctx: ^context_, key_id: i64) -> b8 ---

    @(link_name = "gguf_get_val_str")
    get_val_str :: proc(ctx: ^context_, key_id: i64) -> cstring ---

    @(link_name = "gguf_get_val_data")
    get_val_data :: proc(ctx: ^context_, key_id: i64) -> rawptr ---

    @(link_name = "gguf_get_arr_n")
    get_arr_n :: proc(ctx: ^context_, key_id: i64) -> uint ---

    @(link_name = "gguf_get_arr_data")
    get_arr_data :: proc(ctx: ^context_, key_id: i64) -> rawptr ---

    @(link_name = "gguf_get_arr_str")
    get_arr_str :: proc(ctx: ^context_, key_id: i64, i: uint) -> cstring ---

    @(link_name = "gguf_get_n_tensors")
    get_n_tensors :: proc(ctx: ^context_) -> i64 ---

    @(link_name = "gguf_find_tensor")
    find_tensor :: proc(ctx: ^context_, name: cstring) -> i64 ---

    @(link_name = "gguf_get_tensor_offset")
    get_tensor_offset :: proc(ctx: ^context_, tensor_id: i64) -> uint ---

    @(link_name = "gguf_get_tensor_name")
    get_tensor_name :: proc(ctx: ^context_, tensor_id: i64) -> cstring ---

    @(link_name = "gguf_get_tensor_ne")
    get_tensor_ne :: proc(ctx: ^context_, tensor_id: i64) -> ^i64 ---

    @(link_name = "gguf_get_tensor_type")
    get_tensor_type :: proc(ctx: ^context_, tensor_id: i64) -> ggml.type ---

    @(link_name = "gguf_get_tensor_size")
    get_tensor_size :: proc(ctx: ^context_, tensor_id: i64) -> uint ---

    @(link_name = "gguf_remove_key")
    remove_key :: proc(ctx: ^context_, key: cstring) -> i64 ---

    @(link_name = "gguf_set_val_u8")
    set_val_u8 :: proc(ctx: ^context_, key: cstring, val: u8) ---

    @(link_name = "gguf_set_val_i8")
    set_val_i8 :: proc(ctx: ^context_, key: cstring, val: i8) ---

    @(link_name = "gguf_set_val_u16")
    set_val_u16 :: proc(ctx: ^context_, key: cstring, val: u16) ---

    @(link_name = "gguf_set_val_i16")
    set_val_i16 :: proc(ctx: ^context_, key: cstring, val: i16) ---

    @(link_name = "gguf_set_val_u32")
    set_val_u32 :: proc(ctx: ^context_, key: cstring, val: u32) ---

    @(link_name = "gguf_set_val_i32")
    set_val_i32 :: proc(ctx: ^context_, key: cstring, val: i32) ---

    @(link_name = "gguf_set_val_f32")
    set_val_f32 :: proc(ctx: ^context_, key: cstring, val: f32) ---

    @(link_name = "gguf_set_val_u64")
    set_val_u64 :: proc(ctx: ^context_, key: cstring, val: u64) ---

    @(link_name = "gguf_set_val_i64")
    set_val_i64 :: proc(ctx: ^context_, key: cstring, val: i64) ---

    @(link_name = "gguf_set_val_f64")
    set_val_f64 :: proc(ctx: ^context_, key: cstring, val: f64) ---

    @(link_name = "gguf_set_val_bool")
    set_val_bool :: proc(ctx: ^context_, key: cstring, val: b8) ---

    @(link_name = "gguf_set_val_str")
    set_val_str :: proc(ctx: ^context_, key: cstring, val: cstring) ---

    @(link_name = "gguf_set_arr_data")
    set_arr_data :: proc(ctx: ^context_, key: cstring, type_p: type, data: rawptr, n: uint) ---

    @(link_name = "gguf_set_arr_str")
    set_arr_str :: proc(ctx: ^context_, key: cstring, data: ^cstring, n: uint) ---

    @(link_name = "gguf_set_kv")
    set_kv :: proc(ctx: ^context_, src: ^context_) ---

    @(link_name = "gguf_add_tensor")
    add_tensor :: proc(ctx: ^context_, tensor: ^ggml.tensor) ---

    @(link_name = "gguf_set_tensor_type")
    set_tensor_type :: proc(ctx: ^context_, name: cstring, type_p: ggml.type) ---

    @(link_name = "gguf_set_tensor_data")
    set_tensor_data :: proc(ctx: ^context_, name: cstring, data: rawptr) ---

    @(link_name = "gguf_write_to_file_ptr")
    write_to_file_ptr :: proc(ctx: ^context_, file: ^i32, only_meta: b8) -> b8 ---

    @(link_name = "gguf_write_to_file")
    write_to_file :: proc(ctx: ^context_, fname: cstring, only_meta: b8) -> b8 ---

    @(link_name = "gguf_get_meta_size")
    get_meta_size :: proc(ctx: ^context_) -> uint ---

    @(link_name = "gguf_get_meta_data")
    get_meta_data :: proc(ctx: ^context_, data: rawptr) ---

}

when (ODIN_OS == .Linux) {

when (ODIN_OS == .Linux) {
    foreign import gguf_runic { "../common_libs/linux/libggml.a", "system:stdc++", "system:vulkan", "system:gomp", "../common_libs/linux/libggml-base.a", "../common_libs/linux/libggml-cpu.a", "../common_libs/linux/libggml-vulkan.a", "../common_libs/linux/libllama.a", "../common_libs/linux/libllama-common.a", "../common_libs/linux/libmtmd.a" }
} 

}

when (ODIN_OS == .Windows) {

when (ODIN_OS == .Windows) {
    foreign import gguf_runic { "../common_libs/windows/ggml.lib", "system:ucrt.lib", "system:advapi32.lib", "system:vulkan-1.lib", "../common_libs/windows/ggml-base.lib", "../common_libs/windows/ggml-cpu.lib", "../common_libs/windows/ggml-vulkan.lib", "../common_libs/windows/llama.lib", "../common_libs/windows/llama-common.lib", "../common_libs/windows/mtmd.lib" }
} 

}

