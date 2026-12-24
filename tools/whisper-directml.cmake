# Only the private copy in whisper-rs-sys OUT_DIR is modified. Use the same
# external encoder graph and f32 embedding layout as CoreML and OpenVINO.
set(impl "${copy_root}/src/whisper.cpp")
file(READ "${impl}" source)
if(source MATCHES "yamusic_set_encoder")
    return()
endif()
set(decl "static bool whisper_encode_external(const whisper_state & wstate) {")
set(ret "return use_coreml || use_openvino;")
set(call "whisper_openvino_encode(wstate.ctx_openvino, mel, wstate.embd_enc);")
foreach(anchor IN ITEMS decl ret call)
    string(FIND "${source}" "${${anchor}}" pos)
    if(pos EQUAL -1)
        message(FATAL_ERROR "Review DirectML encoder hook for this whisper.cpp version: ${anchor}")
    endif()
endforeach()
set(bridge [=[
using yamusic_encoder_fn = int (*)(void *, const float *, size_t, float *, size_t);
static thread_local yamusic_encoder_fn yamusic_encoder = nullptr;
static thread_local void * yamusic_user = nullptr;
extern "C" void yamusic_set_encoder(yamusic_encoder_fn fn, void * user) {
    yamusic_encoder = fn;
    yamusic_user = user;
}
]=])
set(run [=[
#else
            // The external encoder graph uses CPU-backed, contiguous f32 tensors.
            if (!yamusic_encoder || !wstate.embd_enc->data ||
                !yamusic_encoder(yamusic_user, wstate.inp_mel.data(), wstate.inp_mel.size(),
                    static_cast<float *>(wstate.embd_enc->data), ggml_nelements(wstate.embd_enc))) {
                return false;
            }
]=])
string(REPLACE "${decl}" "${bridge}\n${decl}" source "${source}")
string(REPLACE "${ret}" "return yamusic_encoder || use_coreml || use_openvino;" source "${source}")
string(REPLACE "${call}" "${call}\n${run}" source "${source}")
file(WRITE "${impl}" "${source}")
