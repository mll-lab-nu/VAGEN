"""GLM-4.6V chat-template and multimodal rendering."""

from vagen.models.qwen.qwen import QwenModelAdapter


class GLMModelAdapter(QwenModelAdapter):
    """Incrementally render GLM's ``[gMASK]<sop>`` conversation protocol.

    Edges render exactly as Qwen's; the difference is that GLM's template puts nothing
    between messages, so a continuation strips the whole scaffold.
    """

    def message_separator(self) -> list[int]:
        return []


__all__ = ["GLMModelAdapter"]
