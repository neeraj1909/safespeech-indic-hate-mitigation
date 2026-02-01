"""Configuration dataclasses for SafeSpeech."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class ClassifierTrainingConfig:
    """Configuration for hate speech classifier training."""
    
    learning_rate: float = 1e-5
    batch_size: int = 16
    num_epochs: int = 10
    warmup_steps: int = 0
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    max_seq_length: int = 512
    early_stopping_patience: int = 10
    gradient_accumulation_steps: int = 1
    fp16: bool = True
    seed: int = 42


@dataclass
class MLMTrainingConfig:
    """Configuration for MLM training."""
    
    learning_rate: float = 1e-5
    batch_size: int = 8
    num_epochs: int = 5
    mask_probability: float = 0.15
    max_seq_length: int = 512
    fp16: bool = True
    seed: int = 42


@dataclass
class IntegratedGradientsConfig:
    """Configuration for Integrated Gradients."""
    
    n_steps: int = 50
    internal_batch_size: int = 1


@dataclass
class MitigationConfig:
    """Configuration for hate intensity mitigation."""
    
    top_k_ratio: float = 0.30
    max_iterations: int = 5
    top_k_replacements: int = 10


@dataclass
class DatasetConfig:
    """Configuration for a dataset."""
    
    name: str
    train: str
    test: str
    validation: Optional[str] = None
    text_column: str = "text"
    label_column: str = "label"


@dataclass
class ModelConfig:
    """Configuration for model selection."""
    
    name: str
    model_type: str = "multilingual"


@dataclass
class SafeSpeechConfig:
    """Main configuration for SafeSpeech pipeline."""
    
    model: ModelConfig = field(default_factory=lambda: ModelConfig(
        name="google/muril-base-cased",
        model_type="multilingual"
    ))
    classifier_training: ClassifierTrainingConfig = field(
        default_factory=ClassifierTrainingConfig
    )
    mlm_training: MLMTrainingConfig = field(default_factory=MLMTrainingConfig)
    integrated_gradients: IntegratedGradientsConfig = field(
        default_factory=IntegratedGradientsConfig
    )
    mitigation: MitigationConfig = field(default_factory=MitigationConfig)
    output_dir: Path = Path("outputs")
    device: str = "cuda"
    
    @classmethod
    def from_yaml(cls, config_path: str | Path) -> "SafeSpeechConfig":
        """Load configuration from YAML file."""
        with open(config_path) as f:
            config_dict = yaml.safe_load(f)
        
        model_config = ModelConfig(
            name=config_dict.get("models", {}).get("multilingual", {}).get(
                "name", "google/muril-base-cased"
            ),
            model_type="multilingual"
        )
        
        training_cfg = config_dict.get("training", {}).get("classifier", {})
        classifier_training = ClassifierTrainingConfig(
            learning_rate=training_cfg.get("learning_rate", 1e-5),
            batch_size=training_cfg.get("batch_size", 16),
            num_epochs=training_cfg.get("num_epochs", 10),
            warmup_steps=training_cfg.get("warmup_steps", 0),
            weight_decay=training_cfg.get("weight_decay", 0.01),
            adam_beta1=training_cfg.get("adam_beta1", 0.9),
            adam_beta2=training_cfg.get("adam_beta2", 0.999),
            max_seq_length=training_cfg.get("max_seq_length", 512),
            early_stopping_patience=training_cfg.get("early_stopping_patience", 10),
            gradient_accumulation_steps=training_cfg.get("gradient_accumulation_steps", 1),
            fp16=training_cfg.get("fp16", True),
            seed=training_cfg.get("seed", 42),
        )
        
        mlm_cfg = config_dict.get("training", {}).get("mlm", {})
        mlm_training = MLMTrainingConfig(
            learning_rate=mlm_cfg.get("learning_rate", 1e-5),
            batch_size=mlm_cfg.get("batch_size", 8),
            num_epochs=mlm_cfg.get("num_epochs", 5),
            mask_probability=mlm_cfg.get("mask_probability", 0.15),
            max_seq_length=mlm_cfg.get("max_seq_length", 512),
            fp16=mlm_cfg.get("fp16", True),
            seed=mlm_cfg.get("seed", 42),
        )
        
        ig_cfg = config_dict.get("integrated_gradients", {})
        ig_config = IntegratedGradientsConfig(
            n_steps=ig_cfg.get("n_steps", 50),
            internal_batch_size=ig_cfg.get("internal_batch_size", 1),
        )
        
        mit_cfg = config_dict.get("mitigation", {})
        mitigation_config = MitigationConfig(
            top_k_ratio=mit_cfg.get("top_k_ratio", 0.30),
            max_iterations=mit_cfg.get("max_iterations", 5),
            top_k_replacements=mit_cfg.get("top_k_replacements", 10),
        )
        
        output_cfg = config_dict.get("output", {})
        output_dir = Path(output_cfg.get("models_dir", "outputs"))
        
        return cls(
            model=model_config,
            classifier_training=classifier_training,
            mlm_training=mlm_training,
            integrated_gradients=ig_config,
            mitigation=mitigation_config,
            output_dir=output_dir,
        )


LANGUAGE_MODEL_MAP = {
    "hindi": "l3cube-pune/hindi-bert-v2",
    "marathi": "l3cube-pune/marathi-roberta",
    "tamil": "l3cube-pune/tamil-bert",
    "telugu": "l3cube-pune/telugu-bert",
    "bengali": "l3cube-pune/bengali-bert",
    "assamese": "l3cube-pune/assamese-bert",
    "multilingual": "google/muril-base-cased",
}


def get_model_name(language: str, use_multilingual: bool = False) -> str:
    """Get the model name for a given language."""
    if use_multilingual:
        return LANGUAGE_MODEL_MAP["multilingual"]
    return LANGUAGE_MODEL_MAP.get(language, LANGUAGE_MODEL_MAP["multilingual"])
