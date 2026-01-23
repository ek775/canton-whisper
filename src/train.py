import torch
from transformers import Seq2SeqTrainer

from whisper3 import get_whisper_model, get_whisper_pipe, \
    get_whisper_data_collator, get_whisper_processor
from dataloader import load_data
from analyze import load_metrics

from dotenv import load_dotenv
import os

load_dotenv()  # Load environment variables from .env file

def main(training_args) -> None:
    """
    Main training function to set up and start the training process.
    Args:
        training_args: Training arguments for the Seq2SeqTrainer.
    Returns:
        None: The final model will be pushed to the hub after training.
    """
    hf_token = os.getenv("HF_TOKEN")
    if hf_token is None:
        raise ValueError("HF_TOKEN environment variable not set. A Hugging Face token is required to push the model to the hub.")

    trainer = Seq2SeqTrainer(
        args = training_args,
        model=get_whisper_model(),
        train_dataset=load_data()["train"],
        eval_dataset=load_data()["validation"],
        data_collator=get_whisper_data_collator(),  # Define your data collator if needed
        compute_metrics=load_metrics(),  # Define your metrics function if needed
        tokenizer=get_whisper_processor(),  # Whisper feature exractor can be used as tokenizer
    )

    trainer.train()
    trainer.push_to_hub(token=hf_token)


if __name__ == "__main__":
    import argparse
    from transformers import Seq2SeqTrainingArguments

    parser = argparse.ArgumentParser(description="Train a Whisper model using Hugging Face Transformers.")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./whisper-small-hi",
        help="Directory to save the trained model and checkpoints.",
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for training.")
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=1,
        help="Number of gradient accumulation steps. Increase by 2x for every 2x decrease in batch size.",
    )
    parser.add_argument("--learning-rate", type=float, default=1e-5, help="Learning rate for training.")
    parser.add_argument("--warmup-steps", type=int, default=500, help="Number of warmup steps.")
    parser.add_argument("--max-steps", type=int, default=5000, help="Maximum number of training steps.")
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        default=True,
        help="Enable gradient checkpointing to save memory.",
    )
    parser.add_argument(
        "--no-gradient-checkpointing",
        dest="gradient_checkpointing",
        action="store_false",
        help="Disable gradient checkpointing.",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        default=True,
        help="Enable mixed precision training (FP16).",
    )
    parser.add_argument(
        "--no-fp16",
        dest="fp16",
        action="store_false",
        help="Disable mixed precision training.",
    )
    parser.add_argument(
        "--evaluation-strategy",
        type=str,
        default="steps",
        choices=["no", "steps", "epoch"],
        help="Evaluation strategy to adopt during training.",
    )
    parser.add_argument(
        "--per-device-eval-batch-size",
        type=int,
        default=8,
        help="Batch size per device for evaluation.",
    )
    parser.add_argument(
        "--predict-with-generate",
        action="store_true",
        default=True,
        help="Use generation for prediction during evaluation.",
    )
    parser.add_argument(
        "--no-predict-with-generate",
        dest="predict_with_generate",
        action="store_false",
        help="Disable generation for prediction during evaluation.",
    )
    parser.add_argument(
        "--generation-max-length",
        type=int,
        default=225,
        help="Maximum length for generation during evaluation.",
    )
    parser.add_argument("--save-steps", type=int, default=1000, help="Number of steps between checkpoints.")
    parser.add_argument("--eval-steps", type=int, default=1000, help="Number of steps between evaluations.")
    parser.add_argument("--logging-steps", type=int, default=25, help="Number of steps between logging.")
    parser.add_argument(
        "--report-to",
        type=str,
        nargs="+",
        default=["tensorboard"],
        help="List of integrations to report results to (e.g., tensorboard, wandb).",
    )
    parser.add_argument(
        "--load-best-model-at-end",
        action="store_true",
        default=True,
        help="Load the best model at the end of training.",
    )
    parser.add_argument(
        "--no-load-best-model-at-end",
        dest="load_best_model_at_end",
        action="store_false",
        help="Do not load the best model at the end of training.",
    )
    parser.add_argument(
        "--metric-for-best-model",
        type=str,
        default="wer",
        help="Metric to use for selecting the best model.",
    )
    parser.add_argument(
        "--greater-is-better",
        action="store_true",
        default=False,
        help="Whether higher metric values are better.",
    )
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        default=True,
        help="Push the trained model to Hugging Face Hub.",
    )
    parser.add_argument(
        "--no-push-to-hub",
        dest="push_to_hub",
        action="store_false",
        help="Do not push the trained model to Hugging Face Hub.",
    )
    args = parser.parse_args()

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        gradient_checkpointing=args.gradient_checkpointing,
        fp16=args.fp16,
        evaluation_strategy=args.evaluation_strategy,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        predict_with_generate=args.predict_with_generate,
        generation_max_length=args.generation_max_length,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        logging_steps=args.logging_steps,
        report_to=args.report_to,
        load_best_model_at_end=args.load_best_model_at_end,
        metric_for_best_model=args.metric_for_best_model,
        greater_is_better=args.greater_is_better,
        push_to_hub=args.push_to_hub,
    )

    main(training_args)