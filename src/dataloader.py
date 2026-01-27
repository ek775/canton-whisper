from datasets import Dataset, load_dataset, DatasetDict
from dotenv import load_dotenv
import os, json, requests
from typing import Dict, Any, Iterator
from tqdm import tqdm
from src.audio_crawler import crawl_for_audio

load_dotenv()  # Load environment variables from .env file


def get_audio_file(json_obj: Dict[str, Any]) -> bytes:
    """
    Look up the audio "link" in the JSON object, and download the audio file if possible.
    Uses the audio_crawler module to handle both static HTML and JavaScript-rendered pages.
    """

    link = json_obj.get("link")
    if not link:
        raise Exception("No audio link found in the JSON object")
    
    # Use the crawler to find and download audio
    audio_content = crawl_for_audio(link, use_selenium=True)
    
    if audio_content:
        return audio_content
    else:
        raise Exception(f"Failed to find or download audio from {link}")
    

def format_data(json_obj) -> Dict[str, Any]:
    """
    Formats a JSON object into a flat dictionary suitable for dataset entry.
    Args:
        json_obj (Dict[str, Any]): A JSON object containing data.
    Returns:
        Dict[str, Any]: A flat dictionary with column names.
    """
    new_obj = {}
    for k, v in json_obj.items():
        if isinstance(v, dict):
            # Unpack nested dict into parent
            for sub_k, sub_v in v.items():
                new_obj[sub_k] = sub_v
        elif isinstance(v, list):
            # Convert list (including nested lists) to JSON string
            new_obj[k] = json.dumps(v)
        else:
            new_obj[k] = v
    return new_obj


def read_jsonl(file_path: str) -> Iterator[Dict[str, Any]]:
    """
    Reads a JSONL file and yields JSON objects one at a time.
    Args:
        file_path (str): Path to the JSONL file.
    Yields:
        Dict[str, Any]: A JSON object from each line.
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Reading JSONL file"):
            obj = json.loads(line)
            yield obj


def filter_sampling_rate(json_obj: Dict[str, Any], target_rate: int = 16000) -> bool:    
    """
    Filters JSON objects based on the audio sampling rate.
    Args:
        json_obj (Dict[str, Any]): A JSON object containing data.
        target_rate (int): The desired sampling rate.
    Returns:
        bool: True if the audio sampling rate matches the target rate, False otherwise.
    """
    spq = json_obj.get("sampling_rate")
    if spq and int(spq) == target_rate:
        return True
    else:
        return False


def load_data(file="data/wenetspeech_yue_meta.jsonl") -> Iterator[Dict[str, Any]]:
    """
    Loads dataset from a local JSONL file and converts it to Hugging Face DatasetDict.
    Args:
        file (str): Path to the JSONL file.
    Returns:
        DatasetDict: A Hugging Face DatasetDict containing the loaded data.
    """
    for obj in read_jsonl(file):

        formatted_obj = format_data(obj)

        if not filter_sampling_rate(formatted_obj, target_rate=16000):
            continue

        # try to get audio file from URL
        try:
            audio = get_audio_file(formatted_obj)
        except Exception as e:
            print(f"Error downloading audio: {e}")
            continue
  
        formatted_obj["audio"] = audio
        
        yield formatted_obj


def get_dataloader(repo, dataset_name, hf_token=None) -> DatasetDict:

    if not hf_token:
        hf_token = os.getenv("HF_TOKEN")

    dataset = load_dataset(repo, data_files=f"{dataset_name}/train-00000-of-00001.parquet", 
                           token=hf_token)
    return dataset




if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(description="Load and upload dataset to Hugging Face Hub")
    parser.add_argument("-f", "--file", type=str, default="data/wenetspeech_yue_meta.jsonl",
                        help="Path to the JSONL file containing dataset metadata")
    parser.add_argument("-o", "--output", type=str, default=None,
                        help="Name for the output dataset on Hugging Face Hub")
    args = parser.parse_args()

    output_file_name = args.output if args.output else args.file.split("/")[-1].strip(".jsonl")

    print("Constructing_dataset...")
    dataset = Dataset.from_generator(lambda: load_data(args.file))
    print("===> Dataset created successfully.")

    print("Uploading to Hugging Face Hub...")
    hf_token = os.getenv("HF_TOKEN")
    if hf_token and dataset:
        dataset.push_to_hub("ek775/wenetspeech-yue-luc", config_name=output_file_name, token=hf_token)
    print("===> Dataset uploaded successfully.")
