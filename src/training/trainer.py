"""
Trainer implementation for the customer support chatbot.
"""

import os
import argparse
import time
from typing import Dict, Any, List, Optional, Union, Tuple
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm

from ..utils.config import load_config
from ..utils.logger import setup_logger
from ..data.dataset import CustomerSupportDataset
from ..models.base_model import ChatbotModel
from ..models.peft_model import PEFTModel
from ..models.adapter_model import AdapterModel
from ..models.lora_model import LoRAModel
from .evaluation import compute_metrics

# Set up logger
logger = setup_logger(__name__)

class Trainer:
    """
    Trainer for fine-tuning the chatbot model.
    """
    
    def __init__(
        self,
        model: ChatbotModel,
        train_dataset: CustomerSupportDataset,
        val_dataset: Optional[CustomerSupportDataset] = None,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the trainer.
        
        Args:
            model: Chatbot model to train
            train_dataset: Training dataset
            val_dataset: Validation dataset (optional)
            config: Training configuration (optional)
        """
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.config = config or {}
        
        # Get training parameters
        self.batch_size = self.config.get("batch_size", 4)
        self.learning_rate = self.config.get("learning_rate", 5e-5)
        self.num_epochs = self.config.get("num_epochs", 3)
        self.warmup_steps = self.config.get("warmup_steps", 100)
        self.weight_decay = self.config.get("weight_decay", 0.01)
        self.gradient_accumulation_steps = self.config.get("gradient_accumulation_steps", 4)
        self.eval_steps = self.config.get("eval_steps", 500)
        self.save_steps = self.config.get("save_steps", 1000)
        self.logging_steps = self.config.get("logging_steps", 100)
        
        # Create data loaders
        self.train_dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True
        )
        
        if self.val_dataset:
            self.val_dataloader = DataLoader(
                self.val_dataset,
                batch_size=self.batch_size,
                shuffle=False
            )
        else:
            self.val_dataloader = None
        
        # Set up optimizer and scheduler
        self.optimizer = torch.optim.AdamW(
            self.model.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        total_steps = len(self.train_dataloader) * self.num_epochs // self.gradient_accumulation_steps
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.warmup_steps,
            num_training_steps=total_steps
        )
        
    def train(self, save_path: Optional[str] = None) -> Dict[str, List[float]]:
        """
        Train the model.
        
        Args:
            save_path: Path to save the trained model (optional)
            
        Returns:
            Dict[str, List[float]]: Training metrics
        """
        logger.info("Starting training...")
        
        # Set model to training mode
        self.model.model.train()
        
        # Initialize metrics
        metrics = {
            "train_losses": [],
            "val_losses": [],
            "val_metrics": []
        }
        
        # Training loop
        global_step = 0
        for epoch in range(self.num_epochs):
            logger.info(f"Epoch {epoch+1}/{self.num_epochs}")
            
            epoch_loss = 0
            for step, batch in enumerate(tqdm(self.train_dataloader, desc=f"Epoch {epoch+1}")):
                # Move batch to device
                batch = {k: v.to(self.model.model.device) for k, v in batch.items()}
                
                # Forward pass
                outputs = self.model.model(**batch)
                loss = outputs.loss
                
                # Scale loss for gradient accumulation
                loss = loss / self.gradient_accumulation_steps
                
                # Backward pass
                loss.backward()
                
                # Update metrics
                epoch_loss += loss.item() * self.gradient_accumulation_steps
                
                # Update parameters
                if (step + 1) % self.gradient_accumulation_steps == 0:
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad()
                    global_step += 1
                    
                    # Log progress
                    if global_step % self.logging_steps == 0:
                        logger.info(f"Step {global_step}: Loss = {loss.item() * self.gradient_accumulation_steps:.4f}")
                    
                    # Evaluate
                    if self.val_dataloader and global_step % self.eval_steps == 0:
                        val_loss, val_metric = self.evaluate()
                        metrics["val_losses"].append(val_loss)
                        metrics["val_metrics"].append(val_metric)
                        logger.info(f"Validation - Loss: {val_loss:.4f}, Metric: {val_metric:.4f}")
                        
                        # Set model back to training mode
                        self.model.model.train()
                    
                    # Save model
                    if save_path and global_step % self.save_steps == 0:
                        self._save_checkpoint(save_path, global_step)
            
            # Compute average epoch loss
            avg_epoch_loss = epoch_loss / len(self.train_dataloader)
            metrics["train_losses"].append(avg_epoch_loss)
            logger.info(f"Epoch {epoch+1} - Average Loss: {avg_epoch_loss:.4f}")
            
            # Evaluate at the end of each epoch
            if self.val_dataloader:
                val_loss, val_metric = self.evaluate()
                metrics["val_losses"].append(val_loss)
                metrics["val_metrics"].append(val_metric)
                logger.info(f"Epoch {epoch+1} - Validation Loss: {val_loss:.4f}, Metric: {val_metric:.4f}")
                
                # Set model back to training mode
                self.model.model.train()
        
        # Save final model
        if save_path:
            self._save_checkpoint(save_path, global_step, is_final=True)
        
        logger.info("Training completed!")
        return metrics
    
    def evaluate(self) -> Tuple[float, float]:
        """
        Evaluate the model on the validation dataset.
        
        Returns:
            Tuple[float, float]: Validation loss and metric
        """
        if not self.val_dataloader:
            logger.warning("No validation dataset provided. Skipping evaluation.")
            return 0.0, 0.0
        
        # Set model to evaluation mode
        self.model.model.eval()
        
        # Initialize metrics
        val_loss = 0.0
        all_preds = []
        all_labels = []
        
        # Evaluation loop
        with torch.no_grad():
            for batch in tqdm(self.val_dataloader, desc="Evaluating"):
                # Move batch to device
                batch = {k: v.to(self.model.model.device) for k, v in batch.items()}
                
                # Forward pass
                outputs = self.model.model(**batch)
                loss = outputs.loss
                
                # Update metrics
                val_loss += loss.item()
                
                # Get predictions and labels for metric computation
                logits = outputs.logits
                preds = torch.argmax(logits, dim=-1)
                labels = batch["labels"]
                
                # Mask out padding and ignored tokens
                mask = labels != -100
                all_preds.extend(preds[mask].cpu().numpy())
                all_labels.extend(labels[mask].cpu().numpy())
        
        # Compute average validation loss
        avg_val_loss = val_loss / len(self.val_dataloader)
        
        # Compute validation metric
        val_metric = compute_metrics(all_preds, all_labels)
        
        return avg_val_loss, val_metric
    
    def _save_checkpoint(self, save_path: str, global_step: int, is_final: bool = False) -> None:
        """
        Save a checkpoint of the model.
        
        Args:
            save_path: Base path to save the checkpoint
            global_step: Global training step
            is_final: Whether this is the final checkpoint
        """
        # Create checkpoint directory
        if is_final:
            checkpoint_dir = save_path
        else:
            checkpoint_dir = f"{save_path}/checkpoint-{global_step}"
        
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Save model
        self.model.save(checkpoint_dir)
        
        logger.info(f"Saved checkpoint to {checkpoint_dir}")

def main():
    """
    Main function to run the trainer from command line.
    """
    parser = argparse.ArgumentParser(description="Train a customer support chatbot")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to configuration file")
    parser.add_argument("--model-type", type=str, choices=["base", "peft", "adapter", "lora"], help="Model type")
    parser.add_argument("--model-name", type=str, help="Pre-trained model name")
    parser.add_argument("--train-data", type=str, help="Path to training data")
    parser.add_argument("--val-data", type=str, help="Path to validation data")
    parser.add_argument("--output-dir", type=str, help="Output directory for the trained model")
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.model_type:
        config["model"]["type"] = args.model_type
    if args.model_name:
        config["model"]["name"] = args.model_name
    if args.train_data:
        config["data"]["train_path"] = args.train_data
    if args.val_data:
        config["data"]["eval_path"] = args.val_data
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = f"models/{config['model']['type']}_{int(time.time())}"
    
    # Load tokenizer and model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    model_name = config["model"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base_model = AutoModelForCausalLM.from_pretrained(model_name)
    
    # Make sure the tokenizer has a padding token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Create model based on type
    model_type = config["model"]["type"]
    if model_type == "base":
        model = ChatbotModel(base_model, tokenizer, config)
    elif model_type == "peft":
        model = PEFTModel(base_model, tokenizer, config)
    elif model_type == "adapter":
        model = AdapterModel(base_model, tokenizer, config)
    elif model_type == "lora":
        model = LoRAModel(base_model, tokenizer, config)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    # Create datasets
    train_dataset = CustomerSupportDataset(
        config["data"]["train_path"],
        tokenizer,
        max_length=config["model"]["max_length"]
    )
    
    val_dataset = CustomerSupportDataset(
        config["data"]["eval_path"],
        tokenizer,
        max_length=config["model"]["max_length"]
    )
    
    # Create trainer
    trainer = Trainer(
        model,
        train_dataset,
        val_dataset,
        config["finetuning"]["training"]
    )
    
    # Train model
    metrics = trainer.train(save_path=output_dir)
    
    # Log final metrics
    logger.info(f"Final training loss: {metrics['train_losses'][-1]:.4f}")
    if metrics["val_losses"]:
        logger.info(f"Final validation loss: {metrics['val_losses'][-1]:.4f}")
        logger.info(f"Final validation metric: {metrics['val_metrics'][-1]:.4f}")
    
    logger.info(f"Model saved to {output_dir}")

if __name__ == "__main__":
    main()
