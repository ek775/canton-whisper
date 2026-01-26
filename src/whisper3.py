import torch
from transformers import WhisperFeatureExtractor, WhisperTokenizer, WhisperProcessor,\
     WhisperForConditionalGeneration, pipeline


default_model_name = "openai/whisper-large-v3"

def get_whisper_pipe(model_name=default_model_name, use_gpu=False) -> pipeline:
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

    model = WhisperForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch_dtype, use_safetensors=True
    )
    model.to(device)

    processor = WhisperProcessor.from_pretrained(model_name)
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=torch_dtype,
        device=device,
    )

    return pipe


def get_whisper_model(model_name=default_model_name, use_gpu=False) -> WhisperForConditionalGeneration:
    """
    Loads the Whisper model and returns the model instance.
    Args:
        model_name (str): The name of the pre-trained Whisper model to load.
        use_gpu (bool): Whether to use GPU if available.
    Returns:
        WhisperForConditionalGeneration: The loaded Whisper model.
    """
    device = "cuda:0" if torch.cuda.is_available() and use_gpu else "cpu"
    torch_dtype = torch.float16 if torch.cuda.is_available() and use_gpu else torch.float32

    model = WhisperForConditionalGeneration.from_pretrained(
        model_name, torch_dtype=torch_dtype, use_safetensors=True
    )
    model.to(device)

    return model

def get_whisper_processor(model_name=default_model_name) -> WhisperProcessor:
    """
    Loads the Whisper processor and returns the processor instance.
    Args:
        model_name (str): The name of the pre-trained Whisper model to load.
    Returns:
        WhisperProcessor: The loaded Whisper processor.
    """
    processor = WhisperProcessor.from_pretrained(model_name)
    return processor

def get_whisper_tokenizer(model_name=default_model_name) -> WhisperTokenizer:
    """
    Loads the Whisper tokenizer and returns the tokenizer instance.
    Args:
        model_name (str): The name of the pre-trained Whisper model to load.
    Returns:
        WhisperTokenizer: The loaded Whisper tokenizer.
    """
    tokenizer = WhisperTokenizer.from_pretrained(model_name)
    return tokenizer

def get_whisper_feature_extractor(model_name=default_model_name) -> WhisperFeatureExtractor:
    """
    Loads the Whisper feature extractor and returns the feature extractor instance.
    Args:
        model_name (str): The name of the pre-trained Whisper model to load.
    Returns:
        WhisperFeatureExtractor: The loaded Whisper feature extractor.
    """
    feature_extractor = WhisperFeatureExtractor.from_pretrained(model_name)
    return feature_extractor