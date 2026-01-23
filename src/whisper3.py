import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline


def get_whisper_pipe(model_name="openai/whisper-large-v3", use_gpu=True) -> pipeline:
    """
    Loads the Whisper model and returns a Hugging Face pipeline for automatic speech recognition.
    Args:
        model_name (str): The name of the pre-trained Whisper model to load.
        use_gpu (bool): Whether to use GPU if available.
    Returns:
        pipeline: A Hugging Face pipeline for automatic speech recognition.
    """
    device = "cuda:0" if torch.cuda.is_available() and use_gpu else "cpu"
    torch_dtype = torch.float16 if torch.cuda.is_available() and use_gpu else torch.float32

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_name, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
    )
    model.to(device)

    processor = AutoProcessor.from_pretrained(model_name)
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=torch_dtype,
        device=device,
    )

    return pipe


def get_whisper_model(model_name="openai/whisper-large-v3", use_gpu=True) -> AutoModelForSpeechSeq2Seq:
    """
    Loads the Whisper model and returns the model instance.
    Args:
        model_name (str): The name of the pre-trained Whisper model to load.
        use_gpu (bool): Whether to use GPU if available.
    Returns:
        AutoModelForSpeechSeq2Seq: The loaded Whisper model.
    """
    device = "cuda:0" if torch.cuda.is_available() and use_gpu else "cpu"
    torch_dtype = torch.float16 if torch.cuda.is_available() and use_gpu else torch.float32

    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_name, torch_dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
    )
    model.to(device)

    return model

def get_whisper_processor(model_name="openai/whisper-large-v3") -> AutoProcessor:
    """
    Loads the Whisper processor and returns the processor instance.
    Args:
        model_name (str): The name of the pre-trained Whisper model to load.
    Returns:
        AutoProcessor: The loaded Whisper processor.
    """
    processor = AutoProcessor.from_pretrained(model_name)
    return processor

def get_whisper_data_collator():
    """
    Placeholder for a Whisper-specific data collator.
    Returns:
        None: Currently not implemented.
    """
    return None