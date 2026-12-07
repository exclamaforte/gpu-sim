/* gpu-sim-smhb NEGATIVE CONTROL: forwarding disabled.
 *
 * Preloaded ahead of the fake runtime, this claims the entry point is not
 * supported and hands back no function pointer -- the pre-7q3w.6 world from the
 * caller's side. With it, the two assertions that depend on the export must
 * FAIL and the transfer assertion must never be reached; an arm set that passes
 * with and without the export is not measuring the export.
 */
typedef int CUresult;
#define CUDA_ERROR_NOT_SUPPORTED 801

CUresult cudaGetDriverEntryPoint(const char *symbol, void **funcPtr,
                                 unsigned long long flags, int *supported)
{
    (void)symbol; (void)flags;
    if (funcPtr) *funcPtr = 0;
    if (supported) *supported = 0;
    return CUDA_ERROR_NOT_SUPPORTED;
}
