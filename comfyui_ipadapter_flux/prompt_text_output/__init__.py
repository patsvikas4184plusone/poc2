"""ComfyUI output node exposing a text value in job history."""


class PromptTextOutput:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"text": ("STRING", {"forceInput": True})}}

    RETURN_TYPES = ()
    FUNCTION = "output"
    OUTPUT_NODE = True
    CATEGORY = "text"

    def output(self, text):
        return {"ui": {"text": [text]}}


NODE_CLASS_MAPPINGS = {"PromptTextOutput": PromptTextOutput}
