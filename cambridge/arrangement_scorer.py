"""
Cambridge NY Commercial Landscaping - Floral Arrangement Scorer

This module scores floral arrangements for visual balance, color harmony, and commercial appeal.
Provides objective scoring and improvement suggestions for professional floral displays.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
import json
import math
import numpy as np
from collections import Counter, defaultdict


class ColorFamily(Enum):
    """Primary color families for analysis"""
    RED = "red"
    ORANGE = "orange"
    YELLOW = "yellow"
    GREEN = "green"
    BLUE = "blue"
    PURPLE = "purple"
    PINK = "pink"
    WHITE = "white"
    CREAM = "cream"
    BROWN = "brown"
    BLACK = "black"


class FlowerType(Enum):
    """Categories of flower types"""
    FOCAL = "focal"          # Main attention-grabbing flowers (roses, lilies)
    FILLER = "filler"        # Secondary flowers (baby's breath, waxflower)
    FOLIAGE = "foliage"      # Greenery and leaves
    ACCENT = "accent"        # Special interest elements (berries, pods)
    SEASONAL = "seasonal"    # Season-specific elements


class ArrangementStyle(Enum):
    """Arrangement style categories"""
    TRADITIONAL = "traditional"
    CONTEMPORARY = "contemporary"
    RUSTIC = "rustic"
    MINIMALIST = "minimalist"
    TROPICAL = "tropical"
    SEASONAL = "seasonal"
    CORPORATE = "corporate"
    WEDDING = "wedding"


@dataclass
class FlowerElement:
    """Represents a flower or element in an arrangement"""
    name: str
    flower_type: FlowerType
    color_family: ColorFamily
    quantity: int
    size: str  # small, medium, large
    texture: str  # smooth, rough, delicate, sturdy
    seasonal_availability: List[int] = field(default_factory=list)  # months 1-12
    cost_per_stem: float = 0.0
    fragrance_level: int = 0  # 0-5 scale
    
    @property
    def total_cost(self) -> float:
        """Calculate total cost for this element"""
        return self.quantity * self.cost_per_stem


@dataclass
class ArrangementDescription:
    """Complete description of a floral arrangement"""
    arrangement_id: str
    name: str
    style: ArrangementStyle
    elements: List[FlowerElement]
    container_type: str
    container_color: str
    overall_size: str  # small, medium, large, extra_large
    setting: str  # lobby, office, restaurant, wedding, etc.
    season: int  # month 1-12
    budget_target: float = 0.0
    special_requirements: List[str] = field(default_factory=list)
    
    @property
    def total_cost(self) -> float:
        """Calculate total arrangement cost"""
        return sum(element.total_cost for element in self.elements)
    
    @property
    def color_palette(self) -> List[ColorFamily]:
        """Get all colors used in arrangement"""
        return [element.color_family for element in self.elements]
    
    @property
    def flower_types_used(self) -> List[FlowerType]:
        """Get all flower types used"""
        return [element.flower_type for element in self.elements]


@dataclass
class ArrangementScore:
    """Scoring results for an arrangement"""
    arrangement_id: str
    overall_score: float  # 0-100
    category_scores: Dict[str, float] = field(default_factory=dict)
    strengths: List[str] = field(default_factory=list)
    weaknesses: List[str] = field(default_factory=list)
    improvement_suggestions: List[str] = field(default_factory=list)
    commercial_appeal: float = 0.0
    cost_efficiency: float = 0.0
    seasonal_appropriateness: float = 0.0
    detailed_feedback: Dict[str, Any] = field(default_factory=dict)


class ArrangementScorer:
    """Main arrangement scoring engine"""
    
    def __init__(self):
        """Initialize the scoring engine with evaluation criteria"""
        self.color_harmony_rules = self._init_color_harmony_rules()
        self.balance_weights = self._init_balance_weights()
        self.commercial_factors = self._init_commercial_factors()
        self.seasonal_preferences = self._init_seasonal_preferences()
        
    def _init_color_harmony_rules(self) -> Dict[str, Any]:
        """Initialize color harmony evaluation rules"""
        return {
            # Complementary color pairs (opposite on color wheel)
            "complementary_pairs": [
                (ColorFamily.RED, ColorFamily.GREEN),
                (ColorFamily.ORANGE, ColorFamily.BLUE),
                (ColorFamily.YELLOW, ColorFamily.PURPLE),
                (ColorFamily.PINK, ColorFamily.GREEN)
            ],
            # Analogous colors (adjacent on color wheel)
            "analogous_groups": [
                [ColorFamily.RED, ColorFamily.ORANGE, ColorFamily.PINK],
                [ColorFamily.ORANGE, ColorFamily.YELLOW, ColorFamily.CREAM],
                [ColorFamily.YELLOW, ColorFamily.GREEN, ColorFamily.CREAM],
                [ColorFamily.BLUE, ColorFamily.PURPLE, ColorFamily.GREEN],
                [ColorFamily.PURPLE, ColorFamily.PINK, ColorFamily.RED]
            ],
            # Neutral colors that work with everything
            "neutrals": [ColorFamily.WHITE, ColorFamily.CREAM, ColorFamily.GREEN],
            # Colors that create visual tension (use sparingly)
            "high_contrast": [
                (ColorFamily.RED, ColorFamily.ORANGE),
                (ColorFamily.BLUE, ColorFamily.GREEN),
                (ColorFamily.PURPLE, ColorFamily.ORANGE)
            ]
        }
    
    def _init_balance_weights(self) -> Dict[str, float]:
        """Initialize balance scoring weights"""
        return {
            "focal_flowers": 0.4,    # 40% of visual weight
            "filler_flowers": 0.2,   # 20% of visual weight  
            "foliage": 0.25,         # 25% of visual weight
            "accent_elements": 0.15  # 15% of visual weight
        }
    
    def _init_commercial_factors(self) -> Dict[str, Dict]:
        """Initialize commercial appeal factors by setting"""
        return {
            "lobby": {
                "preferred_styles": [ArrangementStyle.CORPORATE, ArrangementStyle.TRADITIONAL],
                "color_preferences": [ColorFamily.WHITE, ColorFamily.CREAM, ColorFamily.GREEN],
                "size_preference": "large",
                "longevity_importance": 0.8
            },
            "office": {
                "preferred_styles": [ArrangementStyle.CONTEMPORARY, ArrangementStyle.MINIMALIST],
                "color_preferences": [ColorFamily.WHITE, ColorFamily.GREEN, ColorFamily.YELLOW],
                "size_preference": "medium",
                "longevity_importance": 0.9
            },
            "restaurant": {
                "preferred_styles": [ArrangementStyle.RUSTIC, ArrangementStyle.SEASONAL],
                "color_preferences": [ColorFamily.ORANGE, ColorFamily.RED, ColorFamily.YELLOW],
                "size_preference": "medium",
                "longevity_importance": 0.7
            },
            "wedding": {
                "preferred_styles": [ArrangementStyle.WEDDING, ArrangementStyle.TRADITIONAL],
                "color_preferences": [ColorFamily.WHITE, ColorFamily.PINK, ColorFamily.CREAM],
                "size_preference": "large",
                "longevity_importance": 0.6
            }
        }
    
    def _init_seasonal_preferences(self) -> Dict[int, Dict]:
        """Initialize seasonal preferences by month"""
        return {
            1: {"colors": [ColorFamily.WHITE, ColorFamily.RED], "styles": [ArrangementStyle.TRADITIONAL]},
            2: {"colors": [ColorFamily.RED, ColorFamily.PINK], "styles": [ArrangementStyle.TRADITIONAL]},
            3: {"colors": [ColorFamily.YELLOW, ColorFamily.GREEN], "styles": [ArrangementStyle.CONTEMPORARY]},
            4: {"colors": [ColorFamily.PINK, ColorFamily.YELLOW], "styles": [ArrangementStyle.CONTEMPORARY]},
            5: {"colors": [ColorFamily.PINK, ColorFamily.WHITE], "styles": [ArrangementStyle.WEDDING]},
            6: {"colors": [ColorFamily.WHITE, ColorFamily.PINK], "styles": [ArrangementStyle.WEDDING]},
            7: {"colors": [ColorFamily.YELLOW, ColorFamily.ORANGE], "styles": [ArrangementStyle.CONTEMPORARY]},
            8: {"colors": [ColorFamily.YELLOW, ColorFamily.ORANGE], "styles": [ArrangementStyle.CONTEMPORARY]},
            9: {"colors": [ColorFamily.ORANGE, ColorFamily.RED], "styles": [ArrangementStyle.RUSTIC]},
            10: {"colors": [ColorFamily.ORANGE, ColorFamily.BROWN], "styles": [ArrangementStyle.RUSTIC]},
            11: {"colors": [ColorFamily.RED, ColorFamily.ORANGE], "styles": [ArrangementStyle.SEASONAL]},
            12: {"colors": [ColorFamily.RED, ColorFamily.GREEN], "styles": [ArrangementStyle.SEASONAL]}
        }
    
    def score_arrangement(self, arrangement: ArrangementDescription) -> ArrangementScore:
        """Score a complete arrangement across all criteria"""
        
        # Individual category scores
        color_score = self._score_color_harmony(arrangement)
        balance_score = self._score_visual_balance(arrangement)
        proportion_score = self._score_proportions(arrangement)
        texture_score = self._score_texture_variety(arrangement)
        seasonal_score = self._score_seasonal_appropriateness(arrangement)
        commercial_score = self._score_commercial_appeal(arrangement)
        cost_score = self._score_cost_efficiency(arrangement)
        
        # Calculate weighted overall score
        category_scores = {
            "color_harmony": color_score,
            "visual_balance": balance_score,  
            "proportions": proportion_score,
            "texture_variety": texture_score,
            "seasonal_appropriateness": seasonal_score,
            "commercial_appeal": commercial_score,
            "cost_efficiency": cost_score
        }
        
        # Weight categories by importance
        weights = {
            "color_harmony": 0.20,
            "visual_balance": 0.20,
            "proportions": 0.15,
            "texture_variety": 0.10,
            "seasonal_appropriateness": 0.15,
            "commercial_appeal": 0.15,
            "cost_efficiency": 0.05
        }
        
        overall_score = sum(weights[category] * score for category, score in category_scores.items())
        
        # Generate feedback
        strengths, weaknesses, suggestions = self._generate_feedback(arrangement, category_scores)
        
        return ArrangementScore(
            arrangement_id=arrangement.arrangement_id,
            overall_score=overall_score,
            category_scores=category_scores,
            strengths=strengths,
            weaknesses=weaknesses,
            improvement_suggestions=suggestions,
            commercial_appeal=commercial_score,
            cost_efficiency=cost_score,
            seasonal_appropriateness=seasonal_score,
            detailed_feedback=self._generate_detailed_feedback(arrangement, category_scores)
        )
    
    def _score_color_harmony(self, arrangement: ArrangementDescription) -> float:
        """Score color harmony and palette cohesion"""
        colors = arrangement.color_palette
        if not colors:
            return 0.0
        
        color_counts = Counter(colors)
        unique_colors = list(color_counts.keys())
        
        score = 50.0  # Base score
        
        # Bonus for appropriate color count (2-4 colors ideal)
        color_count = len(unique_colors)
        if 2 <= color_count <= 4:
            score += 20
        elif color_count == 1:
            score += 10  # Monochromatic can work
        elif color_count > 6:
            score -= 15  # Too many colors
        
        # Check for complementary pairs
        for color1, color2 in self.color_harmony_rules["complementary_pairs"]:
            if color1 in unique_colors and color2 in unique_colors:
                score += 15
        
        # Check for analogous color groups
        for group in self.color_harmony_rules["analogous_groups"]:
            matching_colors = [c for c in unique_colors if c in group]
            if len(matching_colors) >= 2:
                score += 10
        
        # Bonus for neutrals (they balance other colors)
        neutral_count = sum(1 for color in unique_colors if color in self.color_harmony_rules["neutrals"])
        score += neutral_count * 5
        
        # Penalty for high contrast combinations
        for color1, color2 in self.color_harmony_rules["high_contrast"]:
            if color1 in unique_colors and color2 in unique_colors:
                # Check if there's a neutral to balance it
                if not any(c in unique_colors for c in self.color_harmony_rules["neutrals"]):
                    score -= 10
        
        return min(100.0, max(0.0, score))
    
    def _score_visual_balance(self, arrangement: ArrangementDescription) -> float:
        """Score visual balance and weight distribution"""
        elements_by_type = defaultdict(list)
        for element in arrangement.elements:
            elements_by_type[element.flower_type].append(element)
        
        score = 50.0  # Base score
        
        # Check for presence of focal flowers (essential)
        focal_elements = elements_by_type.get(FlowerType.FOCAL, [])
        if focal_elements:
            score += 20
            # Ideal number of focal flowers is 3-7 (odd numbers create visual interest)
            focal_count = sum(e.quantity for e in focal_elements)
            if 3 <= focal_count <= 7 and focal_count % 2 == 1:
                score += 10
        else:
            score -= 30  # Major penalty for no focal point
        
        # Check for supporting elements
        if elements_by_type.get(FlowerType.FILLER):
            score += 15
        if elements_by_type.get(FlowerType.FOLIAGE):
            score += 15
        
        # Balance between flower types
        total_stems = sum(e.quantity for e in arrangement.elements)
        if total_stems > 0:
            focal_ratio = sum(e.quantity for e in elements_by_type.get(FlowerType.FOCAL, [])) / total_stems
            if 0.3 <= focal_ratio <= 0.5:  # Focal flowers should be 30-50% of arrangement
                score += 10
            
            foliage_ratio = sum(e.quantity for e in elements_by_type.get(FlowerType.FOLIAGE, [])) / total_stems
            if 0.2 <= foliage_ratio <= 0.4:  # Foliage should be 20-40%
                score += 10
        
        # Size variation creates visual interest
        sizes_present = set(e.size for e in arrangement.elements)
        if len(sizes_present) >= 2:
            score += 10
        
        return min(100.0, max(0.0, score))
    
    def _score_proportions(self, arrangement: ArrangementDescription) -> float:
        """Score proportional relationships and scale"""
        score = 50.0  # Base score
        
        # Container to flower proportion
        container_size_map = {"small": 1, "medium": 2, "large": 3, "extra_large": 4}
        arrangement_size_map = {"small": 1, "medium": 2, "large": 3, "extra_large": 4}
        
        container_size = container_size_map.get(arrangement.container_color, 2)
        arr_size = arrangement_size_map.get(arrangement.overall_size, 2)
        
        # Ideal ratio is 1.5:1 to 2:1 (arrangement to container)
        ratio = arr_size / container_size if container_size > 0 else 1
        if 1.3 <= ratio <= 2.2:
            score += 20
        elif 1.0 <= ratio <= 1.3 or 2.2 <= ratio <= 2.8:
            score += 10
        else:
            score -= 10
        
        # Height variation creates visual interest
        flower_sizes = [e.size for e in arrangement.elements]
        size_variety = len(set(flower_sizes))
        score += min(15, size_variety * 5)
        
        # Golden ratio considerations for stem counts
        total_stems = sum(e.quantity for e in arrangement.elements)
        if total_stems > 0:
            # Fibonacci numbers create pleasing proportions
            fibonacci_numbers = [1, 2, 3, 5, 8, 13, 21, 34]
            if total_stems in fibonacci_numbers:
                score += 15
            elif any(abs(total_stems - fib) <= 1 for fib in fibonacci_numbers):
                score += 10
        
        return min(100.0, max(0.0, score))
    
    def _score_texture_variety(self, arrangement: ArrangementDescription) -> float:
        """Score texture variety and tactile interest"""
        score = 50.0  # Base score
        
        textures = [e.texture for e in arrangement.elements]
        texture_variety = len(set(textures))
        
        # Ideal is 2-4 different textures
        if 2 <= texture_variety <= 4:
            score += 30
        elif texture_variety == 1:
            score -= 20  # Monotonous
        elif texture_variety > 4:
            score -= 10  # Too busy
        
        # Bonus for good texture combinations
        texture_set = set(textures)
        good_combinations = [
            {"smooth", "rough"},
            {"delicate", "sturdy"},
            {"smooth", "delicate"},
            {"rough", "sturdy"}
        ]
        
        for combo in good_combinations:
            if combo.issubset(texture_set):
                score += 10
        
        return min(100.0, max(0.0, score))
    
    def _score_seasonal_appropriateness(self, arrangement: ArrangementDescription) -> float:
        """Score how well arrangement fits the season"""
        score = 50.0  # Base score
        
        seasonal_prefs = self.seasonal_preferences.get(arrangement.season, {})
        preferred_colors = seasonal_prefs.get("colors", [])
        preferred_styles = seasonal_prefs.get("styles", [])
        
        # Check color alignment with season
        arrangement_colors = set(arrangement.color_palette)
        seasonal_colors = set(preferred_colors)
        color_match = len(arrangement_colors.intersection(seasonal_colors))
        score += color_match * 10
        
        # Check style alignment
        if arrangement.style in preferred_styles:
            score += 20
        
        # Check flower availability
        for element in arrangement.elements:
            if arrangement.season in element.seasonal_availability:
                score += 5
            elif not element.seasonal_availability:  # Year-round availability
                score += 2
            else:
                score -= 10  # Out of season
        
        return min(100.0, max(0.0, score))
    
    def _score_commercial_appeal(self, arrangement: ArrangementDescription) -> float:
        """Score commercial viability for the intended setting"""
        score = 50.0  # Base score
        
        setting_factors = self.commercial_factors.get(arrangement.setting, {})
        
        # Style appropriateness
        preferred_styles = setting_factors.get("preferred_styles", [])
        if arrangement.style in preferred_styles:
            score += 20
        
        # Color appropriateness
        preferred_colors = setting_factors.get("color_preferences", [])
        color_matches = sum(1 for color in arrangement.color_palette if color in preferred_colors)
        score += min(20, color_matches * 5)
        
        # Size appropriateness
        preferred_size = setting_factors.get("size_preference", "medium")
        if arrangement.overall_size == preferred_size:
            score += 15
        
        # Longevity considerations
        longevity_importance = setting_factors.get("longevity_importance", 0.5)
        if longevity_importance > 0.7:
            # Prefer hardy flowers for high-longevity settings
            hardy_flowers = sum(1 for e in arrangement.elements if "sturdy" in e.texture.lower())
            if hardy_flowers > 0:
                score += 10
        
        # Fragrance considerations (important for some settings)
        if arrangement.setting in ["restaurant", "office"]:
            strong_fragrance_count = sum(1 for e in arrangement.elements if e.fragrance_level > 3)
            if strong_fragrance_count == 0:
                score += 10  # Low fragrance is better for these settings
            else:
                score -= strong_fragrance_count * 5
        
        return min(100.0, max(0.0, score))
    
    def _score_cost_efficiency(self, arrangement: ArrangementDescription) -> float:
        """Score cost efficiency relative to impact"""
        score = 50.0  # Base score
        
        if arrangement.budget_target <= 0:
            return 70.0  # Neutral score if no budget specified
        
        actual_cost = arrangement.total_cost
        budget = arrangement.budget_target
        
        # Score based on budget adherence
        if actual_cost <= budget:
            # Under budget is good, but way under might mean underwhelming
            ratio = actual_cost / budget
            if 0.8 <= ratio <= 1.0:
                score += 30  # Perfect range
            elif 0.6 <= ratio < 0.8:
                score += 20  # Good value
            elif 0.4 <= ratio < 0.6:
                score += 10  # Maybe too minimal
            else:
                score += 5   # Very minimal
        else:
            # Over budget
            over_ratio = actual_cost / budget
            if over_ratio <= 1.2:
                score -= 10  # Slightly over
            elif over_ratio <= 1.5:
                score -= 25  # Significantly over
            else:
                score -= 40  # Way over budget
        
        # Value per visual impact
        focal_flower_cost = sum(e.total_cost for e in arrangement.elements if e.flower_type == FlowerType.FOCAL)
        if focal_flower_cost > 0 and actual_cost > 0:
            focal_ratio = focal_flower_cost / actual_cost
            if 0.4 <= focal_ratio <= 0.7:  # Good investment in focal elements
                score += 15
        
        return min(100.0, max(0.0, score))
    
    def _generate_feedback(self, arrangement: ArrangementDescription, 
                          category_scores: Dict[str, float]) -> Tuple[List[str], List[str], List[str]]:
        """Generate strengths, weaknesses, and suggestions"""
        strengths = []
        weaknesses = []
        suggestions = []
        
        # Analyze category scores
        for category, score in category_scores.items():
            category_name = category.replace("_", " ").title()
            
            if score >= 80:
                strengths.append(f"Excellent {category_name.lower()}")
            elif score >= 70:
                strengths.append(f"Good {category_name.lower()}")
            elif score <= 50:
                weaknesses.append(f"Weak {category_name.lower()}")
        
        # Specific suggestions based on analysis
        colors = arrangement.color_palette
        if len(set(colors)) > 6:
            suggestions.append("Reduce color variety - limit to 3-4 main colors for better cohesion")
        elif len(set(colors)) == 1:
            suggestions.append("Add accent colors to create visual interest while maintaining harmony")
        
        # Flower type suggestions
        flower_types = arrangement.flower_types_used
        if FlowerType.FOCAL not in flower_types:
            suggestions.append("Add focal flowers (roses, lilies, peonies) to create a strong centerpiece")
        if FlowerType.FOLIAGE not in flower_types:
            suggestions.append("Include foliage to provide structure and fill negative space")
        
        # Seasonal suggestions
        if category_scores["seasonal_appropriateness"] < 60:
            seasonal_prefs = self.seasonal_preferences.get(arrangement.season, {})
            preferred_colors = seasonal_prefs.get("colors", [])
            if preferred_colors:
                color_names = [c.value for c in preferred_colors]
                suggestions.append(f"Consider seasonal colors: {', '.join(color_names)}")
        
        # Commercial suggestions
        if category_scores["commercial_appeal"] < 60:
            setting_factors = self.commercial_factors.get(arrangement.setting, {})
            preferred_styles = setting_factors.get("preferred_styles", [])
            if preferred_styles:
                style_names = [s.value for s in preferred_styles]
                suggestions.append(f"Adjust style for {arrangement.setting}: consider {', '.join(style_names)}")
        
        # Cost efficiency suggestions
        if category_scores["cost_efficiency"] < 60:
            if arrangement.total_cost > arrangement.budget_target:
                suggestions.append("Reduce costs by substituting expensive focal flowers or reducing quantities")
            else:
                suggestions.append("Investment in higher-impact elements could improve visual appeal")
        
        return strengths, weaknesses, suggestions
    
    def _generate_detailed_feedback(self, arrangement: ArrangementDescription, 
                                  category_scores: Dict[str, float]) -> Dict[str, Any]:
        """Generate detailed technical feedback"""
        return {
            "color_analysis": {
                "palette": [c.value for c in arrangement.color_palette],
                "unique_colors": len(set(arrangement.color_palette)),
                "harmony_type": self._identify_harmony_type(arrangement.color_palette),
                "recommendations": self._get_color_recommendations(arrangement.color_palette)
            },
            "composition_analysis": {
                "focal_elements": sum(1 for e in arrangement.elements if e.flower_type == FlowerType.FOCAL),
                "total_stems": sum(e.quantity for e in arrangement.elements),
                "size_variety": len(set(e.size for e in arrangement.elements)),
                "texture_variety": len(set(e.texture for e in arrangement.elements))
            },
            "cost_breakdown": {
                "total_cost": arrangement.total_cost,
                "budget_utilization": (arrangement.total_cost / arrangement.budget_target * 100) if arrangement.budget_target > 0 else 0,
                "cost_by_type": {
                    flower_type.value: sum(e.total_cost for e in arrangement.elements if e.flower_type == flower_type)
                    for flower_type in FlowerType
                }
            }
        }
    
    def _identify_harmony_type(self, colors: List[ColorFamily]) -> str:
        """Identify the type of color harmony used"""
        unique_colors = list(set(colors))
        
        if len(unique_colors) == 1:
            return "monochromatic"
        
        # Check for complementary
        for color1, color2 in self.color_harmony_rules["complementary_pairs"]:
            if color1 in unique_colors and color2 in unique_colors:
                return "complementary"
        
        # Check for analogous
        for group in self.color_harmony_rules["analogous_groups"]:
            matching = [c for c in unique_colors if c in group]
            if len(matching) >= len(unique_colors) * 0.7:
                return "analogous"
        
        # Check for triadic (three evenly spaced colors)
        if len(unique_colors) == 3:
            return "triadic"
        
        return "complex"
    
    def _get_color_recommendations(self, colors: List[ColorFamily]) -> List[str]:
        """Get specific color recommendations"""
        recommendations = []
        unique_colors = list(set(colors))
        
        if len(unique_colors) > 5:
            recommendations.append("Simplify palette - choose 3-4 main colors")
        
        # Check for missing neutrals
        neutrals = [c for c in unique_colors if c in self.color_harmony_rules["neutrals"]]
        if not neutrals and len(unique_colors) > 2:
            recommendations.append("Add white, cream, or green to balance bold colors")
        
        # Check for high contrast issues
        for color1, color2 in self.color_harmony_rules["high_contrast"]:
            if color1 in unique_colors and color2 in unique_colors:
                if not neutrals:
                    recommendations.append(f"Add neutral color to balance {color1.value} and {color2.value}")
        
        return recommendations


# API Functions for external integration
def score_single_arrangement(arrangement_data: Dict) -> ArrangementScore:
    """Score a single arrangement from dictionary data"""
    # Convert dictionary to ArrangementDescription
    elements = []
    for elem_data in arrangement_data.get("elements", []):
        element = FlowerElement(
            name=elem_data["name"],
            flower_type=FlowerType(elem_data["flower_type"]),
            color_family=ColorFamily(elem_data["color_family"]),
            quantity=elem_data["quantity"],
            size=elem_data["size"],
            texture=elem_data["texture"],
            seasonal_availability=elem_data.get("seasonal_availability", []),
            cost_per_stem=elem_data.get("cost_per_stem", 0.0),
            fragrance_level=elem_data.get("fragrance_level", 0)
        )
        elements.append(element)
    
    arrangement = ArrangementDescription(
        arrangement_id=arrangement_data["arrangement_id"],
        name=arrangement_data["name"],
        style=ArrangementStyle(arrangement_data["style"]),
        elements=elements,
        container_type=arrangement_data["container_type"],
        container_color=arrangement_data["container_color"],
        overall_size=arrangement_data["overall_size"],
        setting=arrangement_data["setting"],
        season=arrangement_data["season"],
        budget_target=arrangement_data.get("budget_target", 0.0),
        special_requirements=arrangement_data.get("special_requirements", [])
    )
    
    scorer = ArrangementScorer()
    return scorer.score_arrangement(arrangement)


def quick_arrangement_check(arrangement_dict: Dict) -> Dict:
    """Quick arrangement evaluation for basic feedback"""
    score = score_single_arrangement(arrangement_dict)
    
    return {
        "arrangement_id": score.arrangement_id,
        "overall_score": round(score.overall_score, 1),
        "grade": _score_to_grade(score.overall_score),
        "top_strength": score.strengths[0] if score.strengths else "No major strengths identified",
        "main_weakness": score.weaknesses[0] if score.weaknesses else "No major weaknesses identified",
        "key_suggestion": score.improvement_suggestions[0] if score.improvement_suggestions else "Arrangement looks good overall",
        "commercial_appeal": round(score.commercial_appeal, 1),
        "cost_efficiency": round(score.cost_efficiency, 1)
    }


def _score_to_grade(score: float) -> str:
    """Convert numerical score to letter grade"""
    if score >= 90:
        return "A"
    elif score >= 80:
        return "B"
    elif score >= 70:
        return "C"
    elif score >= 60:
        return "D"
    else:
        return "F"


if __name__ == "__main__":
    # Example usage with sample arrangement
    print("Cambridge NY Commercial Landscaping - Arrangement Scorer")
    print("=" * 55)
    
    # Sample arrangement data
    sample_arrangement = {
        "arrangement_id": "ARR001",
        "name": "Corporate Lobby Display",
        "style": "corporate",
        "container_type": "ceramic vase",
        "container_color": "white",
        "overall_size": "large", 
        "setting": "lobby",
        "season": 4,  # April
        "budget_target": 75.00,
        "elements": [
            {
                "name": "White Roses",
                "flower_type": "focal",
                "color_family": "white",
                "quantity": 5,
                "size": "large",
                "texture": "smooth",
                "seasonal_availability": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                "cost_per_stem": 4.50,
                "fragrance_level": 2
            },
            {
                "name": "Baby's Breath",
                "flower_type": "filler",
                "color_family": "white", 
                "quantity": 8,
                "size": "small",
                "texture": "delicate",
                "seasonal_availability": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                "cost_per_stem": 2.25,
                "fragrance_level": 0
            },
            {
                "name": "Eucalyptus",
                "flower_type": "foliage",
                "color_family": "green",
                "quantity": 6,
                "size": "medium",
                "texture": "sturdy",
                "seasonal_availability": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                "cost_per_stem": 3.00,
                "fragrance_level": 1
            }
        ]
    }
    
    # Score the arrangement
    score = score_single_arrangement(sample_arrangement)
    
    print(f"Arrangement: {sample_arrangement['name']}")
    print(f"Overall Score: {score.overall_score:.1f}/100 ({_score_to_grade(score.overall_score)})")
    print(f"Commercial Appeal: {score.commercial_appeal:.1f}/100")
    print(f"Cost Efficiency: {score.cost_efficiency:.1f}/100")
    print()
    
    print("Category Scores:")
    for category, category_score in score.category_scores.items():
        print(f"  {category.replace('_', ' ').title()}: {category_score:.1f}/100")
    print()
    
    print("Strengths:")
    for strength in score.strengths:
        print(f"  • {strength}")
    print()
    
    print("Areas for Improvement:")
    for weakness in score.weaknesses:
        print(f"  • {weakness}")
    print()
    
    print("Recommendations:")
    for suggestion in score.improvement_suggestions:
        print(f"  • {suggestion}")
    print()
    
    # Quick check example
    print("Quick Check Result:")
    quick_result = quick_arrangement_check(sample_arrangement)
    print(f"Grade: {quick_result['grade']} ({quick_result['overall_score']}/100)")
    print(f"Key Suggestion: {quick_result['key_suggestion']}")