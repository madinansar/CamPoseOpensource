"""GPU detection with a preference order (default: A100, then L4, then T4).

A script cannot request a GPU type: on Colab you pick it under Runtime > Change runtime type,
and Kaggle only offers T4/P100. What this module does is check which GPU the session got:

  * the GPU's tier in the preference list is printed and saved to config.json,
  * with --gpu_preference "A100,L4,T4" a GPU outside the list stops the run before any work,
  * bf16 autocast (--use_fp16 1, the B2 default) needs compute capability >= 8.0
    (A100 = 8.0, L4 = 8.9). T4 is 7.5, so there we fall back to fp32 and say so:
    numerically closer to the bf16 runs than fp16 + loss scaling, but slower.
    Mark T4 runs in the results; mixing precisions across seeds is a confound.
"""
import torch

DEFAULT_PREFERENCE = ("A100", "L4", "T4")


def detect_gpu():
    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(0)
    return {
        "name": props.name,
        "capability": f"{props.major}.{props.minor}",
        "memory_gb": round(props.total_memory / 1024**3, 1),
        "native_bf16": props.major >= 8,
    }


def tier(gpu_name, preference=DEFAULT_PREFERENCE):
    """Index of the first preference entry contained in the GPU name, or None."""
    name = gpu_name.upper()
    for i, key in enumerate(preference):
        if key.upper() in name:
            return i
    return None


def apply_gpu_profile(args):
    """Check the GPU against args.gpu_preference and fix up precision. Mutates and returns args."""
    preference = tuple(s.strip() for s in args.gpu_preference.split(",") if s.strip()) or DEFAULT_PREFERENCE
    gpu = detect_gpu()
    if gpu is None:
        raise SystemExit("No CUDA GPU found. Training needs one (the data loader renders and embeds on GPU).")

    t = tier(gpu["name"], preference)
    print(f"GPU: {gpu['name']} (sm {gpu['capability']}, {gpu['memory_gb']} GB); preference {' > '.join(preference)}")
    if t is None:
        if args.gpu_strict:
            raise SystemExit(f"GPU {gpu['name']} is not in --gpu_preference {','.join(preference)}. "
                             "Change the runtime type and relaunch (training resumes from the last checkpoint).")
        print(f"WARNING: {gpu['name']} is not in the preference list; continuing because --gpu_strict 0")
    elif t > 0:
        print(f"Note: got {preference[t]}, not {preference[0]}. If a better GPU is available, switch runtime and relaunch; "
              "resume picks up from the last checkpoint.")

    if args.use_fp16 and not gpu["native_bf16"]:
        print(f"WARNING: {gpu['name']} has no native bf16; switching to fp32 (use_fp16=0). "
              "This run's precision differs from bf16 runs on A100/L4; record it.")
        args.use_fp16 = False

    args.gpu_name = gpu["name"]
    args.gpu_tier = t
    return args
