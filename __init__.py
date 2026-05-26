try:
    from .model.language_model.llava_llama import LlavaLlamaForCausalLM
except ImportError:
    # Model imports may fail if dependencies are not available
    # This allows other parts of the package (like mm_utils) to be imported
    LlavaLlamaForCausalLM = None

