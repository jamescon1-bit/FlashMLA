"""
Cambridge NY Plant Identification System
=======================================

Image-based plant species identification using FlashMLA attention mechanisms.
Provides inference pipeline that accepts plant photos and returns species identification,
health assessment, and care recommendations for Cambridge NY's commercial operations.

Integrates with FlashMLA's efficient attention computation for real-time plant recognition.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

import numpy as np
from PIL import Image
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Union
import json
import base64
from io import BytesIO
from datetime import datetime
import cv2

# Import FlashMLA components (simulated for demo - in production would import actual FlashMLA modules)
try:
    from flash_mla import flash_mla_with_kvcache, get_mla_metadata
except ImportError:
    # Fallback for demo environment
    def flash_mla_with_kvcache(*args, **kwargs):
        return torch.randn(1, 512, 768)  # Simulated attention output
    
    def get_mla_metadata(*args, **kwargs):
        return {"attention_heads": 12, "hidden_dim": 768}


@dataclass
class PlantIdentificationResult:
    """Result of plant identification inference"""
    species_name: str
    scientific_name: str
    confidence_score: float
    alternative_species: List[Tuple[str, float]]  # (species_name, confidence)
    health_indicators: Dict[str, float]
    care_recommendations: List[str]
    image_analysis: Dict[str, Any]
    processing_time: float
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class HealthIndicators:
    """Detailed health indicators extracted from plant image"""
    leaf_color_health: float      # 0-1 scale
    leaf_shape_integrity: float   # 0-1 scale
    growth_pattern: float         # 0-1 scale
    pest_disease_signs: float     # 0-1 scale (1 = no signs, 0 = severe)
    overall_vitality: float       # 0-1 scale
    watering_status: str          # "underwatered", "optimal", "overwatered"
    light_adequacy: str           # "insufficient", "adequate", "excessive"


class PlantFeatureExtractor(nn.Module):
    """Feature extraction network using EfficientNet backbone with FlashMLA attention"""
    
    def __init__(self, num_classes: int = 100, hidden_dim: int = 768, num_attention_heads: int = 12):
        super().__init__()
        
        # EfficientNet backbone for feature extraction
        self.backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        backbone_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Identity()  # Remove classification head
        
        # Project backbone features to attention dimension
        self.feature_projection = nn.Linear(backbone_features, hidden_dim)
        
        # FlashMLA attention layers for enhanced feature processing
        self.attention_layers = nn.ModuleList([
            FlashMLAAttentionLayer(hidden_dim, num_attention_heads)
            for _ in range(4)
        ])
        
        # Health assessment branch
        self.health_assessment = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, 6)  # 6 health indicators
        )
        
        # Species classification head
        self.species_classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        
        # Feature normalization
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = x.size(0)
        
        # Extract features from backbone
        backbone_features = self.backbone(x)  # Shape: (batch_size, backbone_features)
        
        # Project to attention dimension
        features = self.feature_projection(backbone_features)  # (batch_size, hidden_dim)
        features = features.unsqueeze(1)  # (batch_size, 1, hidden_dim)
        
        # Apply attention layers
        for attention_layer in self.attention_layers:
            features = attention_layer(features)
        
        # Normalize features
        features = self.layer_norm(features)
        features = features.squeeze(1)  # (batch_size, hidden_dim)
        
        # Health assessment
        health_scores = self.health_assessment(features)
        health_scores = torch.sigmoid(health_scores)  # Ensure 0-1 range
        
        # Species classification
        species_logits = self.species_classifier(features)
        
        return species_logits, health_scores, features


class FlashMLAAttentionLayer(nn.Module):
    """Simplified FlashMLA attention layer for plant feature processing"""
    
    def __init__(self, hidden_dim: int, num_heads: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.value_proj = nn.Linear(hidden_dim, hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(0.1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Self-attention with residual connection
        residual = x
        x = self.norm1(x)
        
        batch_size, seq_len, hidden_dim = x.shape
        
        # Multi-head attention computation
        q = self.query_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = self.key_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        v = self.value_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        
        # In production, this would use actual FlashMLA optimized attention
        # For demo, using standard attention computation
        q = q.transpose(1, 2)  # (batch, heads, seq_len, head_dim)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        attention_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_output = torch.matmul(attention_probs, v)
        
        # Reshape and project
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, hidden_dim
        )
        attention_output = self.output_proj(attention_output)
        
        x = residual + attention_output
        
        # MLP with residual connection
        residual = x
        x = self.norm2(x)
        x = residual + self.mlp(x)
        
        return x


class CambridgePlantIdentifier:
    """Main plant identification system for Cambridge NY"""
    
    def __init__(self, model_path: Optional[str] = None, device: str = "cpu"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
        # Plant species mapping
        self.species_mapping = self._load_species_mapping()
        self.num_species = len(self.species_mapping)
        
        # Initialize model
        self.model = PlantFeatureExtractor(num_classes=self.num_species)
        
        if model_path:
            self.load_model(model_path)
        else:
            # For demo, initialize with random weights
            print("Warning: Using randomly initialized model. Load trained weights for production use.")
        
        self.model.to(self.device)
        self.model.eval()
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Health indicator names
        self.health_indicators = [
            "leaf_color_health",
            "leaf_shape_integrity", 
            "growth_pattern",
            "pest_disease_signs",
            "overall_vitality",
            "watering_status_score"
        ]
        
    def _load_species_mapping(self) -> Dict[int, Tuple[str, str]]:
        """Load species index to name mapping"""
        # In production, this would load from trained model metadata
        species_data = {
            0: ("Pothos", "Epipremnum aureum"),
            1: ("Snake Plant", "Sansevieria trifasciata"),
            2: ("ZZ Plant", "Zamioculcas zamiifolia"),
            3: ("Peace Lily", "Spathiphyllum wallisii"),
            4: ("Fiddle Leaf Fig", "Ficus lyrata"),
            5: ("Dracaena Marginata", "Dracaena marginata"),
            6: ("Monstera", "Monstera deliciosa"),
            7: ("Rubber Plant", "Ficus elastica"),
            8: ("Philodendron", "Philodendron hederaceum"),
            9: ("Bird of Paradise", "Strelitzia reginae"),
            # Add more species as needed
        }
        return species_data
    
    def load_model(self, model_path: str):
        """Load trained model weights"""
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded model from {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
    
    def preprocess_image(self, image_input: Union[str, np.ndarray, Image.Image]) -> torch.Tensor:
        """Preprocess image for model inference"""
        
        if isinstance(image_input, str):
            # Base64 encoded image
            try:
                image_data = base64.b64decode(image_input)
                image = Image.open(BytesIO(image_data)).convert('RGB')
            except:
                # File path
                image = Image.open(image_input).convert('RGB')
        elif isinstance(image_input, np.ndarray):
            # NumPy array (OpenCV format)
            image = Image.fromarray(cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB))
        elif isinstance(image_input, Image.Image):
            image = image_input.convert('RGB')
        else:
            raise ValueError("Unsupported image input type")
        
        # Apply transformations
        image_tensor = self.transform(image).unsqueeze(0)  # Add batch dimension
        return image_tensor.to(self.device)
    
    def analyze_image_features(self, image: torch.Tensor) -> Dict[str, Any]:
        """Extract detailed image analysis features"""
        
        # Convert to numpy for OpenCV processing
        image_np = image.squeeze(0).cpu().numpy().transpose(1, 2, 0)
        image_np = ((image_np * [0.229, 0.224, 0.225]) + [0.485, 0.456, 0.406])  # Denormalize
        image_np = np.clip(image_np * 255, 0, 255).astype(np.uint8)
        
        # Color analysis
        hsv = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV)
        
        # Calculate dominant colors in different regions
        green_mask = cv2.inRange(hsv, np.array([35, 40, 40]), np.array([85, 255, 255]))
        brown_mask = cv2.inRange(hsv, np.array([10, 50, 20]), np.array([25, 255, 200]))
        yellow_mask = cv2.inRange(hsv, np.array([25, 40, 40]), np.array([35, 255, 255]))
        
        green_ratio = np.sum(green_mask > 0) / (image_np.shape[0] * image_np.shape[1])
        brown_ratio = np.sum(brown_mask > 0) / (image_np.shape[0] * image_np.shape[1])
        yellow_ratio = np.sum(yellow_mask > 0) / (image_np.shape[0] * image_np.shape[1])
        
        # Edge analysis for leaf shape
        gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        
        # Brightness analysis
        brightness = np.mean(cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY))
        
        return {
            "color_analysis": {
                "green_ratio": float(green_ratio),
                "brown_ratio": float(brown_ratio),
                "yellow_ratio": float(yellow_ratio)
            },
            "structural_analysis": {
                "edge_density": float(edge_density),
                "brightness": float(brightness)
            },
            "image_quality": {
                "resolution": f"{image_np.shape[1]}x{image_np.shape[0]}",
                "aspect_ratio": float(image_np.shape[1] / image_np.shape[0])
            }
        }
    
    def interpret_health_scores(self, health_scores: torch.Tensor, image_analysis: Dict[str, Any]) -> HealthIndicators:
        """Interpret raw health scores into detailed health indicators"""
        
        scores = health_scores.cpu().numpy()[0]  # Remove batch dimension
        
        # Map scores to specific health indicators
        leaf_color_health = float(scores[0])
        leaf_shape_integrity = float(scores[1])
        growth_pattern = float(scores[2])
        pest_disease_signs = float(scores[3])
        overall_vitality = float(scores[4])
        watering_score = float(scores[5])
        
        # Determine watering status based on color analysis and score
        green_ratio = image_analysis["color_analysis"]["green_ratio"]
        yellow_ratio = image_analysis["color_analysis"]["yellow_ratio"]
        
        if watering_score < 0.3 or yellow_ratio > 0.2:
            watering_status = "underwatered"
        elif watering_score > 0.7 and green_ratio > 0.6:
            watering_status = "optimal"
        else:
            watering_status = "overwatered"
        
        # Determine light adequacy
        brightness = image_analysis["structural_analysis"]["brightness"]
        if brightness < 80:
            light_adequacy = "insufficient"
        elif brightness > 200:
            light_adequacy = "excessive"
        else:
            light_adequacy = "adequate"
        
        return HealthIndicators(
            leaf_color_health=leaf_color_health,
            leaf_shape_integrity=leaf_shape_integrity,
            growth_pattern=growth_pattern,
            pest_disease_signs=pest_disease_signs,
            overall_vitality=overall_vitality,
            watering_status=watering_status,
            light_adequacy=light_adequacy
        )
    
    def generate_care_recommendations(self, species_name: str, health_indicators: HealthIndicators, 
                                    image_analysis: Dict[str, Any]) -> List[str]:
        """Generate care recommendations based on identification and health assessment"""
        
        recommendations = []
        
        # Watering recommendations
        if health_indicators.watering_status == "underwatered":
            recommendations.append("Increase watering frequency - plant shows signs of dehydration")
        elif health_indicators.watering_status == "overwatered":
            recommendations.append("Reduce watering frequency - soil may be staying too wet")
        
        # Light recommendations
        if health_indicators.light_adequacy == "insufficient":
            recommendations.append("Move plant to a brighter location or add supplemental lighting")
        elif health_indicators.light_adequacy == "excessive":
            recommendations.append("Provide some shade or move away from direct sunlight")
        
        # Health-based recommendations
        if health_indicators.leaf_color_health < 0.6:
            recommendations.append("Address leaf discoloration - check for nutrient deficiencies")
        
        if health_indicators.pest_disease_signs < 0.7:
            recommendations.append("Inspect for pests or diseases - early intervention is key")
        
        if health_indicators.leaf_shape_integrity < 0.5:
            recommendations.append("Remove damaged leaves to encourage new growth")
        
        if health_indicators.overall_vitality < 0.4:
            recommendations.append("Consider professional plant care consultation")
        
        # Species-specific recommendations
        if species_name.lower() in ["snake plant", "zz plant"]:
            if health_indicators.watering_status == "overwatered":
                recommendations.append("These drought-tolerant plants prefer to dry out between waterings")
        
        if species_name.lower() in ["peace lily", "pothos"]:
            if health_indicators.watering_status == "underwatered":
                recommendations.append("These plants prefer consistently moist (not soggy) soil")
        
        return recommendations
    
    @torch.no_grad()
    def identify_plant(self, image_input: Union[str, np.ndarray, Image.Image], 
                      top_k: int = 3) -> PlantIdentificationResult:
        """Main plant identification method"""
        
        start_time = datetime.now()
        
        # Preprocess image
        image_tensor = self.preprocess_image(image_input)
        
        # Analyze image features
        image_analysis = self.analyze_image_features(image_tensor)
        
        # Model inference
        species_logits, health_scores, features = self.model(image_tensor)
        
        # Get top predictions
        species_probs = F.softmax(species_logits, dim=1)
        top_probs, top_indices = torch.topk(species_probs, top_k, dim=1)
        
        # Primary prediction
        primary_idx = top_indices[0, 0].item()
        primary_confidence = top_probs[0, 0].item()
        
        if primary_idx in self.species_mapping:
            species_name, scientific_name = self.species_mapping[primary_idx]
        else:
            species_name, scientific_name = "Unknown Species", "Species not in database"
        
        # Alternative species
        alternative_species = []
        for i in range(1, top_k):
            idx = top_indices[0, i].item()
            conf = top_probs[0, i].item()
            if idx in self.species_mapping:
                alt_name, _ = self.species_mapping[idx]
                alternative_species.append((alt_name, conf))
        
        # Interpret health indicators
        health_indicators = self.interpret_health_scores(health_scores, image_analysis)
        
        # Convert health indicators to dictionary
        health_dict = {
            "leaf_color_health": health_indicators.leaf_color_health,
            "leaf_shape_integrity": health_indicators.leaf_shape_integrity,
            "growth_pattern": health_indicators.growth_pattern,
            "pest_disease_signs": health_indicators.pest_disease_signs,
            "overall_vitality": health_indicators.overall_vitality,
            "watering_status": health_indicators.watering_status,
            "light_adequacy": health_indicators.light_adequacy
        }
        
        # Generate care recommendations
        care_recommendations = self.generate_care_recommendations(
            species_name, health_indicators, image_analysis
        )
        
        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return PlantIdentificationResult(
            species_name=species_name,
            scientific_name=scientific_name,
            confidence_score=primary_confidence,
            alternative_species=alternative_species,
            health_indicators=health_dict,
            care_recommendations=care_recommendations,
            image_analysis=image_analysis,
            processing_time=processing_time
        )
    
    def batch_identify_plants(self, images: List[Union[str, np.ndarray, Image.Image]], 
                             batch_size: int = 8) -> List[PlantIdentificationResult]:
        """Process multiple plant images in batches"""
        
        results = []
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            batch_results = []
            
            for image in batch:
                try:
                    result = self.identify_plant(image)
                    batch_results.append(result)
                except Exception as e:
                    print(f"Error processing image {i}: {e}")
                    # Create error result
                    error_result = PlantIdentificationResult(
                        species_name="Error",
                        scientific_name="Processing failed",
                        confidence_score=0.0,
                        alternative_species=[],
                        health_indicators={},
                        care_recommendations=[f"Error processing image: {str(e)}"],
                        image_analysis={},
                        processing_time=0.0
                    )
                    batch_results.append(error_result)
            
            results.extend(batch_results)
        
        return results
    
    def export_results(self, results: List[PlantIdentificationResult], filepath: str):
        """Export identification results to JSON"""
        
        export_data = []
        for result in results:
            export_data.append({
                "species_name": result.species_name,
                "scientific_name": result.scientific_name,
                "confidence_score": result.confidence_score,
                "alternative_species": result.alternative_species,
                "health_indicators": result.health_indicators,
                "care_recommendations": result.care_recommendations,
                "image_analysis": result.image_analysis,
                "processing_time": result.processing_time,
                "timestamp": result.timestamp.isoformat()
            })
        
        with open(filepath, 'w') as f:
            json.dump(export_data, f, indent=2)


def demo_plant_identifier():
    """Demonstration of the plant identification system"""
    print("Cambridge NY Plant Identification System Demo")
    print("=" * 46)
    
    # Initialize identifier
    identifier = CambridgePlantIdentifier()
    
    print(f"🤖 Model loaded with {identifier.num_species} species")
    print(f"📱 Device: {identifier.device}")
    
    # Create a simple test image (solid green for demo)
    test_image = np.ones((224, 224, 3), dtype=np.uint8) * [50, 200, 50]  # Green image
    
    print("\n🔍 Analyzing test plant image...")
    
    # Perform identification
    result = identifier.identify_plant(test_image)
    
    print(f"\n🌿 Identification Results:")
    print(f"  Species: {result.species_name}")
    print(f"  Scientific Name: {result.scientific_name}")
    print(f"  Confidence: {result.confidence_score:.1%}")
    
    print(f"\n🏥 Health Assessment:")
    for indicator, value in result.health_indicators.items():
        if isinstance(value, float):
            print(f"  {indicator.replace('_', ' ').title()}: {value:.1%}")
        else:
            print(f"  {indicator.replace('_', ' ').title()}: {value}")
    
    print(f"\n💡 Care Recommendations:")
    for rec in result.care_recommendations:
        print(f"  • {rec}")
    
    print(f"\n⚡ Processing Time: {result.processing_time:.2f} seconds")


if __name__ == "__main__":
    demo_plant_identifier()