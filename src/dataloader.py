from datasets import load_dataset
from dotenv import load_dotenv
import os

load_dotenv()  # Load environment variables from .env file


def load_data(dataset_name="ASLP-lab/WenetSpeech-Yue") -> dict:
    """
    Loads a huggingface dataset with authentication token from environment variables.
    Args:
        dataset_name (str): The name of the dataset to load.
    Returns:
        dict: A dictionary containing the `train`, `validation`, and `test` datasets.
    """

    auth_token = os.getenv("HF_TOKEN")
    
    train_data = load_dataset(dataset_name, split="train", token=auth_token)
    val_data = load_dataset(dataset_name, split="validation", token=auth_token)
    test_data = load_dataset(dataset_name, split="test", token=auth_token)

    return {
        "train": train_data,
        "validation": val_data,
        "test": test_data,
    }