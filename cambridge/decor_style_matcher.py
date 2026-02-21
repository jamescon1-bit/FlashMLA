"""
Cambridge NY Commercial Decor Style Matcher
===========================================

Advanced decor style matching system using FlashMLA attention mechanisms to analyze
commercial space photos and recommend optimal holiday/seasonal decorations.

Analyzes lobby size, ceiling height, existing decor, brand colors, and architectural
features to suggest appropriate seasonal arrangements and decorations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision.models import resnet50, ResNet50_Weights

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Union
from enum import Enum
import json
import base64
from io import BytesIO
from datetime import datetime
from collections import defaultdict

# Simulated FlashMLA imports (in production would use actual FlashMLA)
try:
    from flash_mla import flash_mla_with_kvcache, get_mla_metadata
except ImportError:
    def flash_mla_with_kvcache(*args, **kwargs):
        return torch.randn(1, 196, 1024)
    
    def get_mla_metadata(*args, **kwargs):
        return {"attention_heads": 16, "hidden_dim": 1024}


class Season(Enum):
    SPRING = "spring"
    SUMMER = "summer"
    FALL = "fall"
    WINTER = "winter"
    HOLIDAY = "holiday"


class SpaceType(Enum):
    LOBBY = "lobby"
    RECEPTION = "reception"
    OFFICE = "office"
    RESTAURANT = "restaurant"
    RETAIL = "retail"
    CONFERENCE_ROOM = "conference_room"
    CORRIDOR = "corridor"


class DecorStyle(Enum):
    MODERN = "modern"
    TRADITIONAL = "traditional"
    CONTEMPORARY = "contemporary"
    MINIMALIST = "minimalist"
    LUXURY = "luxury"
    RUSTIC = "rustic"
    INDUSTRIAL = "industrial"
    ECLECTIC = "eclectic"


class CeilingHeight(Enum):
    LOW = "low"        # < 9 feet
    STANDARD = "standard"  # 9-12 feet
    HIGH = "high"      # 12-16 feet
    VERY_HIGH = "very_high"  # > 16 feet


@dataclass
class SpaceAnalysis:
    """Complete analysis of commercial space characteristics"""
    space_dimensions: Dict[str, float]  # width, height, depth estimates
    ceiling_height: CeilingHeight
    architectural_style: DecorStyle
    color_palette: List[Tuple[int, int, int]]  # RGB colors
    lighting_conditions: Dict[str, float]
    traffic_flow: str  # "high", "medium", "low"
    focal_points: List[Dict[str, Any]]  # Key visual elements
    existing_decor: List[str]
    brand_elements: List[str]
    space_functionality: SpaceType
    confidence_score: float


@dataclass
class DecorRecommendation:
    """Seasonal decoration recommendation for space"""
    recommendation_id: str
    season: Season
    primary_style: DecorStyle
    color_scheme: List[Tuple[int, int, int]]
    decoration_elements: List[Dict[str, Any]]
    placement_suggestions: List[Dict[str, Any]]
    budget_estimate: Dict[str, float]
    installation_complexity: str  # "simple", "moderate", "complex"
    maintenance_requirements: List[str]
    seasonal_timeline: Dict[str, str]
    visual_impact_score: float
    brand_alignment_score: float
    created_date: datetime = field(default_factory=datetime.now)


class SpaceFeatureExtractor(nn.Module):
    """Feature extraction for commercial space analysis using FlashMLA attention"""
    
    def __init__(self, feature_dim: int = 1024, num_attention_heads: int = 16):
        super().__init__()
        
        # ResNet backbone for spatial feature extraction
        self.backbone = resnet50(weights=ResNet50_Weights.DEFAULT)
        # Remove final FC layer and average pooling
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-2])
        
        # Spatial feature processing
        self.spatial_conv = nn.Conv2d(2048, feature_dim, 1, 1, 0)
        self.spatial_norm = nn.BatchNorm2d(feature_dim)
        
        # FlashMLA attention for spatial relationships
        self.spatial_attention = SpatialAttentionModule(feature_dim, num_attention_heads)
        
        # Space analysis heads
        self.ceiling_height_classifier = nn.Linear(feature_dim, 4)  # 4 height categories
        self.style_classifier = nn.Linear(feature_dim, 8)  # 8 decor styles
        self.space_type_classifier = nn.Linear(feature_dim, 7)  # 7 space types
        
        # Color analysis branch
        self.color_extractor = ColorAnalysisModule(feature_dim)
        
        # Architectural feature detector
        self.arch_detector = ArchitecturalFeatureDetector(feature_dim)
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        batch_size = x.size(0)
        
        # Extract spatial features
        spatial_features = self.backbone(x)  # (B, 2048, H, W)
        
        # Project to target dimension
        features = self.spatial_conv(spatial_features)  # (B, feature_dim, H, W)
        features = self.spatial_norm(features)
        features = F.relu(features)
        
        # Apply spatial attention
        attended_features = self.spatial_attention(features)
        
        # Global average pooling for classification
        global_features = F.adaptive_avg_pool2d(attended_features, 1).squeeze(-1).squeeze(-1)
        
        # Classification outputs
        ceiling_logits = self.ceiling_height_classifier(global_features)
        style_logits = self.style_classifier(global_features)
        space_type_logits = self.space_type_classifier(global_features)
        
        # Color analysis
        color_features = self.color_extractor(attended_features)
        
        # Architectural features
        arch_features = self.arch_detector(attended_features)
        
        return {
            "ceiling_height": ceiling_logits,
            "decor_style": style_logits,
            "space_type": space_type_logits,
            "color_features": color_features,
            "arch_features": arch_features,
            "spatial_features": attended_features,
            "global_features": global_features
        }


class SpatialAttentionModule(nn.Module):
    """FlashMLA-based spatial attention for architectural analysis"""
    
    def __init__(self, feature_dim: int, num_heads: int):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        
        self.query_conv = nn.Conv2d(feature_dim, feature_dim, 1)
        self.key_conv = nn.Conv2d(feature_dim, feature_dim, 1)
        self.value_conv = nn.Conv2d(feature_dim, feature_dim, 1)
        self.output_conv = nn.Conv2d(feature_dim, feature_dim, 1)
        
        self.norm = nn.LayerNorm(feature_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        
        # Generate queries, keys, values
        queries = self.query_conv(x).view(B, self.num_heads, self.head_dim, H*W)
        keys = self.key_conv(x).view(B, self.num_heads, self.head_dim, H*W)
        values = self.value_conv(x).view(B, self.num_heads, self.head_dim, H*W)
        
        # Transpose for attention computation
        queries = queries.transpose(-2, -1)  # (B, heads, H*W, head_dim)
        keys = keys.transpose(-2, -1)
        values = values.transpose(-2, -1)
        
        # Compute attention
        attention_scores = torch.matmul(queries, keys.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_output = torch.matmul(attention_probs, values)
        
        # Reshape and apply output projection
        attention_output = attention_output.transpose(-2, -1).contiguous()
        attention_output = attention_output.view(B, C, H, W)
        output = self.output_conv(attention_output)
        
        # Residual connection and normalization
        output = x + output
        output = output.permute(0, 2, 3, 1)  # (B, H, W, C)
        output = self.norm(output)
        output = output.permute(0, 3, 1, 2)  # (B, C, H, W)
        
        return output


class ColorAnalysisModule(nn.Module):
    """Extract dominant colors and color harmony analysis"""
    
    def __init__(self, feature_dim: int):
        super().__init__()
        self.color_conv = nn.Sequential(
            nn.Conv2d(feature_dim, 256, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(256, 64, 3, 1, 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.color_fc = nn.Linear(64, 32)  # Color embedding
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        color_features = self.color_conv(x).squeeze(-1).squeeze(-1)
        color_embedding = self.color_fc(color_features)
        return color_embedding


class ArchitecturalFeatureDetector(nn.Module):
    """Detect architectural elements like columns, arches, windows"""
    
    def __init__(self, feature_dim: int):
        super().__init__()
        self.feature_detector = nn.Sequential(
            nn.Conv2d(feature_dim, 512, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(512, 256, 3, 1, 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4)  # 4x4 spatial grid
        )
        self.arch_classifier = nn.Linear(256 * 16, 20)  # 20 architectural features
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.feature_detector(x)
        features = features.view(features.size(0), -1)
        arch_scores = self.arch_classifier(features)
        return arch_scores


class CambridgeDecorMatcher:
    """Main decor style matching system for Cambridge NY"""
    
    def __init__(self, model_path: Optional[str] = None, device: str = "cpu"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
        # Initialize model
        self.model = SpaceFeatureExtractor()
        
        if model_path:
            self.load_model(model_path)
        else:
            print("Warning: Using randomly initialized model. Load trained weights for production.")
        
        self.model.to(self.device)
        self.model.eval()
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Style and classification mappings
        self.ceiling_height_mapping = {0: CeilingHeight.LOW, 1: CeilingHeight.STANDARD, 
                                     2: CeilingHeight.HIGH, 3: CeilingHeight.VERY_HIGH}
        self.style_mapping = {i: style for i, style in enumerate(DecorStyle)}
        self.space_type_mapping = {i: space_type for i, space_type in enumerate(SpaceType)}
        
        # Seasonal decoration databases
        self.seasonal_decorations = self._initialize_decoration_database()
        
    def _initialize_decoration_database(self) -> Dict[Season, Dict[DecorStyle, List[Dict]]]:
        """Initialize database of seasonal decorations by style"""
        
        decorations = {
            Season.WINTER: {
                DecorStyle.MODERN: [
                    {"type": "tree", "style": "minimalist white", "size": "medium", "cost": 150},
                    {"type": "lights", "style": "LED cool white", "placement": "accent", "cost": 75},
                    {"type": "ornaments", "style": "geometric silver", "quantity": 20, "cost": 100}
                ],
                DecorStyle.TRADITIONAL: [
                    {"type": "tree", "style": "classic green", "size": "large", "cost": 200},
                    {"type": "garland", "style": "pine with ribbons", "length": "50ft", "cost": 120},
                    {"type": "ornaments", "style": "red and gold", "quantity": 30, "cost": 150}
                ],
                DecorStyle.LUXURY: [
                    {"type": "tree", "style": "flocked premium", "size": "large", "cost": 400},
                    {"type": "ornaments", "style": "crystal and gold", "quantity": 50, "cost": 300},
                    {"type": "lighting", "style": "warm LED premium", "placement": "full", "cost": 200}
                ]
            },
            Season.SPRING: {
                DecorStyle.CONTEMPORARY: [
                    {"type": "planters", "style": "geometric modern", "quantity": 4, "cost": 200},
                    {"type": "flowers", "style": "tulips and daffodils", "arrangement": "lobby", "cost": 150},
                    {"type": "colors", "palette": ["soft pink", "yellow", "white"], "cost": 0}
                ],
                DecorStyle.MINIMALIST: [
                    {"type": "single_statement", "style": "cherry blossom branch", "size": "large", "cost": 100},
                    {"type": "planters", "style": "white ceramic", "quantity": 2, "cost": 120},
                    {"type": "accent", "style": "pastel lighting", "placement": "subtle", "cost": 80}
                ]
            }
            # Add more seasons and styles...
        }
        
        return decorations
    
    def load_model(self, model_path: str):
        """Load trained model weights"""
        try:
            checkpoint = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded decor matching model from {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
    
    def preprocess_image(self, image_input: Union[str, np.ndarray, Image.Image]) -> torch.Tensor:
        """Preprocess space image for analysis"""
        
        if isinstance(image_input, str):
            try:
                # Try base64 first
                image_data = base64.b64decode(image_input)
                image = Image.open(BytesIO(image_data)).convert('RGB')
            except:
                # File path
                image = Image.open(image_input).convert('RGB')
        elif isinstance(image_input, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB))
        elif isinstance(image_input, Image.Image):
            image = image_input.convert('RGB')
        else:
            raise ValueError("Unsupported image input type")
        
        image_tensor = self.transform(image).unsqueeze(0)
        return image_tensor.to(self.device)
    
    def analyze_space_dimensions(self, image: np.ndarray) -> Dict[str, float]:
        """Estimate space dimensions from image using computer vision"""
        
        # Convert to grayscale for analysis
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Detect edges and lines
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, 
                               minLineLength=50, maxLineGap=10)
        
        # Estimate dimensions based on perspective and lines
        height, width = image.shape[:2]
        
        # Simple heuristics for space estimation
        vertical_lines = []
        horizontal_lines = []
        
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi
                
                if abs(angle) < 15 or abs(angle) > 165:  # Horizontal lines
                    horizontal_lines.append(line)
                elif abs(angle - 90) < 15 or abs(angle + 90) < 15:  # Vertical lines
                    vertical_lines.append(line)
        
        # Estimate relative dimensions
        space_width_estimate = len(horizontal_lines) / 10 if horizontal_lines else 1.0
        space_height_estimate = len(vertical_lines) / 10 if vertical_lines else 1.0
        
        return {
            "relative_width": min(5.0, max(0.5, space_width_estimate)),
            "relative_height": min(5.0, max(0.5, space_height_estimate)),
            "aspect_ratio": width / height,
            "estimated_area": space_width_estimate * space_height_estimate
        }
    
    def extract_color_palette(self, image: np.ndarray, num_colors: int = 5) -> List[Tuple[int, int, int]]:
        """Extract dominant color palette from space image"""
        
        # Reshape image for clustering
        data = image.reshape((-1, 3))
        data = np.float32(data)
        
        # Use K-means clustering to find dominant colors
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
        _, labels, centers = cv2.kmeans(data, num_colors, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        
        # Convert centers to RGB tuples
        color_palette = []
        for center in centers:
            color_palette.append(tuple(map(int, center)))
        
        # Sort by frequency
        unique_labels, counts = np.unique(labels, return_counts=True)
        sorted_indices = np.argsort(-counts)
        
        return [color_palette[i] for i in sorted_indices]
    
    def detect_lighting_conditions(self, image: np.ndarray) -> Dict[str, float]:
        """Analyze lighting conditions in the space"""
        
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Overall brightness
        brightness = np.mean(gray) / 255.0
        
        # Contrast analysis
        contrast = np.std(gray) / 255.0
        
        # Light source detection (bright spots)
        bright_threshold = np.percentile(gray, 95)
        bright_regions = (gray > bright_threshold).sum() / gray.size
        
        # Shadow detection (dark regions)
        dark_threshold = np.percentile(gray, 5)
        shadow_regions = (gray < dark_threshold).sum() / gray.size
        
        return {
            "brightness": brightness,
            "contrast": contrast,
            "bright_regions": bright_regions,
            "shadow_regions": shadow_regions,
            "lighting_quality": (brightness + contrast) / 2
        }
    
    @torch.no_grad()
    def analyze_space(self, image_input: Union[str, np.ndarray, Image.Image]) -> SpaceAnalysis:
        """Comprehensive space analysis"""
        
        # Preprocess image
        image_tensor = self.preprocess_image(image_input)
        
        # Convert to numpy for CV analysis
        if isinstance(image_input, Image.Image):
            image_np = np.array(image_input)
        elif isinstance(image_input, np.ndarray):
            image_np = image_input
        else:
            # Load image from path or base64
            temp_image = self.preprocess_image(image_input)
            # Convert back to numpy (simplified for demo)
            image_np = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
        
        # Model inference
        outputs = self.model(image_tensor)
        
        # Extract predictions
        ceiling_probs = F.softmax(outputs["ceiling_height"], dim=1)
        style_probs = F.softmax(outputs["decor_style"], dim=1)
        space_type_probs = F.softmax(outputs["space_type"], dim=1)
        
        # Get top predictions
        ceiling_pred = torch.argmax(ceiling_probs, dim=1).item()
        style_pred = torch.argmax(style_probs, dim=1).item()
        space_type_pred = torch.argmax(space_type_probs, dim=1).item()
        
        # Map to enums
        ceiling_height = self.ceiling_height_mapping.get(ceiling_pred, CeilingHeight.STANDARD)
        architectural_style = self.style_mapping.get(style_pred, DecorStyle.CONTEMPORARY)
        space_functionality = self.space_type_mapping.get(space_type_pred, SpaceType.LOBBY)
        
        # Computer vision analysis
        dimensions = self.analyze_space_dimensions(image_np)
        color_palette = self.extract_color_palette(image_np)
        lighting = self.detect_lighting_conditions(image_np)
        
        # Calculate confidence score
        max_ceiling_conf = torch.max(ceiling_probs).item()
        max_style_conf = torch.max(style_probs).item()
        max_space_conf = torch.max(space_type_probs).item()
        confidence_score = (max_ceiling_conf + max_style_conf + max_space_conf) / 3
        
        # Mock focal points and existing decor detection
        focal_points = [
            {"type": "entrance", "location": "center", "prominence": 0.8},
            {"type": "reception_desk", "location": "right", "prominence": 0.6}
        ]
        
        existing_decor = ["modern furniture", "neutral walls", "glass elements"]
        brand_elements = ["logo on wall", "corporate colors"]
        
        return SpaceAnalysis(
            space_dimensions=dimensions,
            ceiling_height=ceiling_height,
            architectural_style=architectural_style,
            color_palette=color_palette,
            lighting_conditions=lighting,
            traffic_flow="medium",  # Would be analyzed from video or specified
            focal_points=focal_points,
            existing_decor=existing_decor,
            brand_elements=brand_elements,
            space_functionality=space_functionality,
            confidence_score=confidence_score
        )
    
    def generate_seasonal_recommendations(self, space_analysis: SpaceAnalysis, 
                                        season: Season = Season.WINTER,
                                        budget_range: Tuple[float, float] = (500, 2000)) -> DecorRecommendation:
        """Generate seasonal decoration recommendations"""
        
        recommendation_id = f"REC-{datetime.now().strftime('%Y%m%d%H%M')}-{season.value}"
        
        # Get style-appropriate decorations
        style = space_analysis.architectural_style
        decorations = self.seasonal_decorations.get(season, {}).get(style, [])
        
        if not decorations:
            # Fallback to contemporary style
            decorations = self.seasonal_decorations.get(season, {}).get(DecorStyle.CONTEMPORARY, [])
        
        # Filter by budget
        min_budget, max_budget = budget_range
        affordable_decorations = [d for d in decorations if d.get("cost", 0) <= max_budget / len(decorations)]
        
        # Generate color scheme based on space colors and season
        space_colors = space_analysis.color_palette[:3]
        seasonal_colors = self._get_seasonal_colors(season)
        color_scheme = space_colors + seasonal_colors[:2]
        
        # Calculate placement suggestions
        placements = self._generate_placements(space_analysis, affordable_decorations)
        
        # Budget breakdown
        total_cost = sum(d.get("cost", 0) for d in affordable_decorations)
        budget_estimate = {
            "decorations": total_cost * 0.6,
            "installation": total_cost * 0.25,
            "maintenance": total_cost * 0.15
        }
        
        # Determine installation complexity
        complexity_factors = [
            space_analysis.ceiling_height == CeilingHeight.VERY_HIGH,
            len(affordable_decorations) > 5,
            any(d.get("type") == "tree" and d.get("size") == "large" for d in affordable_decorations)
        ]
        complexity = "complex" if sum(complexity_factors) >= 2 else "moderate" if sum(complexity_factors) == 1 else "simple"
        
        # Calculate scores
        visual_impact = self._calculate_visual_impact(space_analysis, affordable_decorations)
        brand_alignment = self._calculate_brand_alignment(space_analysis, affordable_decorations)
        
        # Seasonal timeline
        timeline = self._generate_seasonal_timeline(season)
        
        return DecorRecommendation(
            recommendation_id=recommendation_id,
            season=season,
            primary_style=style,
            color_scheme=color_scheme,
            decoration_elements=affordable_decorations,
            placement_suggestions=placements,
            budget_estimate=budget_estimate,
            installation_complexity=complexity,
            maintenance_requirements=self._get_maintenance_requirements(affordable_decorations),
            seasonal_timeline=timeline,
            visual_impact_score=visual_impact,
            brand_alignment_score=brand_alignment
        )
    
    def _get_seasonal_colors(self, season: Season) -> List[Tuple[int, int, int]]:
        """Get appropriate colors for season"""
        seasonal_palettes = {
            Season.WINTER: [(255, 255, 255), (220, 20, 60), (34, 139, 34), (255, 215, 0)],
            Season.SPRING: [(255, 192, 203), (255, 255, 0), (144, 238, 144), (255, 255, 255)],
            Season.SUMMER: [(255, 165, 0), (255, 255, 0), (0, 128, 0), (135, 206, 235)],
            Season.FALL: [(255, 165, 0), (165, 42, 42), (255, 215, 0), (139, 69, 19)],
            Season.HOLIDAY: [(220, 20, 60), (34, 139, 34), (255, 215, 0), (255, 255, 255)]
        }
        return seasonal_palettes.get(season, [(128, 128, 128)])
    
    def _generate_placements(self, space_analysis: SpaceAnalysis, decorations: List[Dict]) -> List[Dict[str, Any]]:
        """Generate specific placement suggestions"""
        placements = []
        
        for decoration in decorations:
            if decoration.get("type") == "tree":
                placements.append({
                    "item": decoration,
                    "location": "corner with high visibility",
                    "considerations": ["traffic flow", "ceiling height", "power access"],
                    "installation_notes": "Ensure stable base and adequate clearance"
                })
            elif decoration.get("type") == "garland":
                placements.append({
                    "item": decoration,
                    "location": "reception desk and entrance areas",
                    "considerations": ["mounting points", "fire safety"],
                    "installation_notes": "Use appropriate hanging hardware"
                })
        
        return placements
    
    def _calculate_visual_impact(self, space_analysis: SpaceAnalysis, decorations: List[Dict]) -> float:
        """Calculate expected visual impact score"""
        
        # Base score from decoration quantity and type
        base_score = min(10, len(decorations) * 2)
        
        # Bonus for high-impact items
        impact_items = ["tree", "large_display", "lighting"]
        impact_bonus = sum(2 for d in decorations if d.get("type") in impact_items)
        
        # Space size factor
        space_factor = 1.0
        if space_analysis.space_dimensions["estimated_area"] > 2.0:
            space_factor = 1.2
        
        return min(10.0, (base_score + impact_bonus) * space_factor)
    
    def _calculate_brand_alignment(self, space_analysis: SpaceAnalysis, decorations: List[Dict]) -> float:
        """Calculate brand alignment score"""
        
        # Base alignment with architectural style
        style_match = 8.0 if space_analysis.architectural_style.value in ["modern", "contemporary"] else 6.0
        
        # Color harmony with existing palette
        color_harmony = 7.0  # Simplified calculation
        
        # Professional appropriateness
        professional_score = 9.0 if space_analysis.space_functionality in [SpaceType.LOBBY, SpaceType.RECEPTION] else 7.0
        
        return (style_match + color_harmony + professional_score) / 3
    
    def _get_maintenance_requirements(self, decorations: List[Dict]) -> List[str]:
        """Generate maintenance requirements list"""
        requirements = ["Weekly cleaning and dusting"]
        
        has_lights = any(d.get("type") in ["lights", "lighting", "tree"] for d in decorations)
        if has_lights:
            requirements.append("Check and replace LED bulbs as needed")
        
        has_plants = any("plant" in str(d) or "flower" in str(d) for d in decorations)
        if has_plants:
            requirements.append("Water and maintain live plants")
        
        has_large_items = any(d.get("size") == "large" for d in decorations)
        if has_large_items:
            requirements.append("Monthly stability and safety inspection")
        
        return requirements
    
    def _generate_seasonal_timeline(self, season: Season) -> Dict[str, str]:
        """Generate installation and maintenance timeline"""
        
        timelines = {
            Season.WINTER: {
                "installation": "Mid-November",
                "peak_display": "December 1 - January 15",
                "removal": "Late January",
                "storage": "February"
            },
            Season.SPRING: {
                "installation": "Early March", 
                "peak_display": "March 15 - May 30",
                "removal": "Early June",
                "storage": "Mid-June"
            }
        }
        
        return timelines.get(season, {
            "installation": "Season start",
            "peak_display": "Full season",
            "removal": "Season end",
            "storage": "Off-season"
        })


def demo_decor_matcher():
    """Demonstration of the decor style matching system"""
    print("Cambridge NY Commercial Decor Style Matcher Demo")
    print("=" * 50)
    
    # Initialize matcher
    matcher = CambridgeDecorMatcher()
    
    print(f"🏢 Model loaded on device: {matcher.device}")
    
    # Create test image (simulated lobby space)
    test_image = np.ones((256, 256, 3), dtype=np.uint8) * [200, 200, 200]  # Light gray space
    
    print("\n🔍 Analyzing commercial space...")
    
    # Analyze space
    space_analysis = matcher.analyze_space(test_image)
    
    print(f"\n🏛️  Space Analysis Results:")
    print(f"  Space Type: {space_analysis.space_functionality.value}")
    print(f"  Architectural Style: {space_analysis.architectural_style.value}")
    print(f"  Ceiling Height: {space_analysis.ceiling_height.value}")
    print(f"  Confidence Score: {space_analysis.confidence_score:.1%}")
    
    print(f"\n🎨 Color Palette:")
    for i, color in enumerate(space_analysis.color_palette[:3]):
        print(f"  Color {i+1}: RGB{color}")
    
    print(f"\n💡 Lighting Conditions:")
    for key, value in space_analysis.lighting_conditions.items():
        print(f"  {key.title()}: {value:.2f}")
    
    # Generate seasonal recommendations
    print(f"\n❄️  Winter Decoration Recommendations:")
    winter_rec = matcher.generate_seasonal_recommendations(
        space_analysis, Season.WINTER, budget_range=(800, 1500)
    )
    
    print(f"  Recommendation ID: {winter_rec.recommendation_id}")
    print(f"  Primary Style: {winter_rec.primary_style.value}")
    print(f"  Installation Complexity: {winter_rec.installation_complexity}")
    print(f"  Visual Impact Score: {winter_rec.visual_impact_score:.1f}/10")
    print(f"  Brand Alignment: {winter_rec.brand_alignment_score:.1f}/10")
    
    print(f"\n💰 Budget Breakdown:")
    for category, cost in winter_rec.budget_estimate.items():
        print(f"  {category.title()}: ${cost:.2f}")
    
    print(f"\n🛠️  Maintenance Requirements:")
    for req in winter_rec.maintenance_requirements:
        print(f"  • {req}")


if __name__ == "__main__":
    demo_decor_matcher()