"""
GenAI Insight Generator
Generates natural language insights from forecasts and analytics
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from loguru import logger
import yaml
import os


class InsightGenerator:
    """
    LLM-powered insight generation for retail analytics
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.genai_config = self.config.get('genai', {})
        self.enabled = self.genai_config.get('enabled', False)
        
        if self.enabled:
            self._initialize_client()
        else:
            logger.warning("GenAI insights disabled in config")
    
    def _initialize_client(self):
        """Initialize LLM client (OpenAI or Anthropic)"""
        provider = self.genai_config.get('provider', 'openai')
        
        try:
            if provider == 'openai':
                import openai
                openai.api_key = os.getenv('OPENAI_API_KEY')
                self.client = openai
                self.model = self.genai_config.get('model', 'gpt-4')
            
            elif provider == 'anthropic':
                import anthropic
                self.client = anthropic.Anthropic(api_key=os.getenv('ANTHROPIC_API_KEY'))
                self.model = self.genai_config.get('model', 'claude-3-sonnet-20240229')
            
            logger.info(f"Initialized {provider} client with model {self.model}")
        
        except Exception as e:
            logger.error(f"Failed to initialize GenAI client: {e}")
            self.enabled = False
    
    def generate_forecast_summary(self, forecast_data: Dict, 
                                 historical_data: Dict) -> str:
        """
        Generate natural language forecast summary
        
        Args:
            forecast_data: Forecast results and metrics
            historical_data: Historical context
        
        Returns:
            Natural language summary
        """
        if not self.enabled:
            return self._fallback_forecast_summary(forecast_data)
        
        # Prepare context
        context = self._prepare_forecast_context(forecast_data, historical_data)
        
        prompt = f"""Analyze the retail sales forecast and provide a concise business summary.

Data:
{context}

Provide a 3-4 sentence executive summary covering:
1. Overall trend and magnitude
2. Key drivers of the forecast
3. Notable risks or opportunities
4. Actionable insights

Keep it business-focused and avoid technical jargon."""
        
        try:
            summary = self._call_llm(prompt)
            logger.info("Generated forecast summary with LLM")
            return summary
        
        except Exception as e:
            logger.warning(f"LLM call failed: {e}. Using fallback.")
            return self._fallback_forecast_summary(forecast_data)
    
    def detect_and_explain_anomalies(self, data: pd.DataFrame, 
                                     anomaly_threshold: float = 2.5) -> Dict:
        """
        Detect anomalies and generate explanations
        
        Args:
            data: Time series data
            anomaly_threshold: Z-score threshold
        
        Returns:
            Dictionary with anomalies and explanations
        """
        logger.info("Detecting anomalies...")
        
        if 'sales' not in data.columns:
            return {'anomalies': [], 'summary': 'No sales data available'}
        
        # Statistical anomaly detection
        sales = data['sales'].values
        mean = np.mean(sales)
        std = np.std(sales)
        
        z_scores = (sales - mean) / std
        anomaly_mask = np.abs(z_scores) > anomaly_threshold
        
        anomalies = []
        for idx in np.where(anomaly_mask)[0]:
            anomaly_data = {
                'index': int(idx),
                'date': str(data.iloc[idx]['date']) if 'date' in data.columns else str(idx),
                'sales': float(sales[idx]),
                'z_score': float(z_scores[idx]),
                'deviation_pct': float((sales[idx] - mean) / mean * 100)
            }
            
            # Add context
            if 'promotion_active' in data.columns:
                anomaly_data['promotion_active'] = bool(data.iloc[idx]['promotion_active'])
            if 'price' in data.columns:
                anomaly_data['price'] = float(data.iloc[idx]['price'])
            
            anomalies.append(anomaly_data)
        
        # Generate explanation
        if self.enabled and len(anomalies) > 0:
            explanation = self._explain_anomalies_llm(anomalies, data)
        else:
            explanation = self._fallback_anomaly_explanation(anomalies)
        
        return {
            'anomaly_count': len(anomalies),
            'anomalies': anomalies[:10],  # Top 10
            'summary': explanation
        }
    
    def perform_root_cause_analysis(self, metric_change: Dict, 
                                    feature_importance: Dict) -> str:
        """
        Perform root cause analysis for metric changes
        
        Args:
            metric_change: Dictionary with metric changes
            feature_importance: Feature importance rankings
        
        Returns:
            Root cause analysis narrative
        """
        if not self.enabled:
            return self._fallback_root_cause(metric_change, feature_importance)
        
        # Sort features by importance
        sorted_features = sorted(feature_importance.items(), 
                               key=lambda x: x[1], reverse=True)[:10]
        
        prompt = f"""Perform root cause analysis for sales performance change.

Metric Change:
{metric_change}

Top Contributing Features:
{sorted_features}

Provide a structured root cause analysis:
1. Primary driver (most important factor)
2. Secondary contributing factors
3. Recommended corrective actions
4. Confidence level in this analysis

Be specific and actionable."""
        
        try:
            analysis = self._call_llm(prompt)
            logger.info("Generated root cause analysis")
            return analysis
        
        except Exception as e:
            logger.warning(f"LLM failed: {e}")
            return self._fallback_root_cause(metric_change, feature_importance)
    
    def explain_recommendation(self, recommendation: Dict) -> str:
        """
        Explain prescriptive recommendation in business language
        
        Args:
            recommendation: Recommendation dictionary
        
        Returns:
            Natural language explanation
        """
        if not self.enabled:
            return self._fallback_recommendation_explanation(recommendation)
        
        prompt = f"""Translate this prescriptive analytics recommendation into clear business language.

Recommendation:
{recommendation}

Provide:
1. What action to take
2. Why this action is recommended
3. Expected business impact
4. Implementation guidance

Keep it executive-friendly and actionable."""
        
        try:
            explanation = self._call_llm(prompt)
            logger.info("Generated recommendation explanation")
            return explanation
        
        except Exception as e:
            logger.warning(f"LLM failed: {e}")
            return self._fallback_recommendation_explanation(recommendation)
    
    def _call_llm(self, prompt: str) -> str:
        """Call LLM API"""
        provider = self.genai_config.get('provider', 'openai')
        temperature = self.genai_config.get('temperature', 0.3)
        max_tokens = self.genai_config.get('max_tokens', 1000)
        
        if provider == 'openai':
            response = self.client.ChatCompletion.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens
            )
            return response.choices[0].message.content
        
        elif provider == 'anthropic':
            message = self.client.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                temperature=temperature,
                messages=[{"role": "user", "content": prompt}]
            )
            return message.content[0].text
        
        else:
            raise ValueError(f"Unknown provider: {provider}")
    
    def _prepare_forecast_context(self, forecast_data: Dict, 
                                  historical_data: Dict) -> str:
        """Prepare context string for LLM"""
        context = f"""
Forecast Horizon: {forecast_data.get('horizon', 30)} days
Average Predicted Sales: {forecast_data.get('avg_prediction', 0):.2f}
Prediction Trend: {forecast_data.get('trend', 'stable')}
Historical Average: {historical_data.get('avg_sales', 0):.2f}
Forecast vs Historical: {forecast_data.get('vs_historical_pct', 0):.1f}%
Model Accuracy (MAPE): {forecast_data.get('mape', 0):.1f}%
"""
        return context
    
    def _fallback_forecast_summary(self, forecast_data: Dict) -> str:
        """Rule-based fallback summary"""
        avg_pred = forecast_data.get('avg_prediction', 0)
        trend = forecast_data.get('trend', 'stable')
        
        summaries = {
            'increasing': f"Forecast shows increasing trend with average daily sales of {avg_pred:.0f} units. "
                         "Strong momentum expected to continue driven by seasonal factors and promotional activities.",
            
            'decreasing': f"Forecast indicates declining trend with average daily sales of {avg_pred:.0f} units. "
                         "Consider promotional interventions or pricing adjustments to reverse the trend.",
            
            'stable': f"Forecast projects stable performance with average daily sales of {avg_pred:.0f} units. "
                     "Current strategies appear effective. Monitor for any emerging shifts."
        }
        
        return summaries.get(trend, "Forecast generated successfully.")
    
    def _fallback_anomaly_explanation(self, anomalies: List[Dict]) -> str:
        """Rule-based anomaly explanation"""
        if len(anomalies) == 0:
            return "No significant anomalies detected in the data."
        
        positive = sum(1 for a in anomalies if a['deviation_pct'] > 0)
        negative = len(anomalies) - positive
        
        explanation = f"Detected {len(anomalies)} anomalies: {positive} positive spikes and {negative} negative dips. "
        
        # Check for common causes
        promo_anomalies = sum(1 for a in anomalies if a.get('promotion_active', False))
        
        if promo_anomalies > len(anomalies) * 0.5:
            explanation += "Many anomalies coincide with promotional periods, suggesting strong promotion impact. "
        else:
            explanation += "Anomalies appear unrelated to promotions. Investigate external factors like competitor actions or supply issues. "
        
        return explanation
    
    def _fallback_root_cause(self, metric_change: Dict, 
                            feature_importance: Dict) -> str:
        """Rule-based root cause analysis"""
        top_features = sorted(feature_importance.items(), 
                            key=lambda x: x[1], reverse=True)[:3]
        
        analysis = "Root Cause Analysis:\n\n"
        analysis += f"Primary Driver: {top_features[0][0]} (importance: {top_features[0][1]:.2f})\n"
        analysis += f"Contributing Factors: {top_features[1][0]}, {top_features[2][0]}\n\n"
        analysis += "Recommendation: Focus intervention efforts on the primary driver for maximum impact."
        
        return analysis
    
    def _fallback_recommendation_explanation(self, recommendation: Dict) -> str:
        """Rule-based recommendation explanation"""
        explanation = "Prescriptive Recommendation Summary:\n\n"
        
        if 'pricing' in recommendation:
            price_rec = recommendation['pricing']
            explanation += f"• Pricing: Adjust to ${price_rec['optimal_price']:.2f} "
            explanation += f"(expected profit lift: {price_rec.get('profit_lift', 0):.1f}%)\n"
        
        if 'promotion' in recommendation:
            promo_rec = recommendation['promotion']
            if promo_rec.get('should_run_promotion'):
                explanation += f"• Promotion: RUN (ROI: {promo_rec.get('roi_pct', 0):.1f}%)\n"
            else:
                explanation += "• Promotion: SKIP (insufficient ROI)\n"
        
        if 'inventory' in recommendation:
            inv_rec = recommendation['inventory']
            if inv_rec.get('should_order'):
                explanation += f"• Inventory: Order {inv_rec.get('order_amount', 0)} units\n"
        
        return explanation


if __name__ == "__main__":
    # Example usage
    generator = InsightGenerator()
    
    # Example forecast summary
    forecast_data = {
        'horizon': 30,
        'avg_prediction': 125.5,
        'trend': 'increasing',
        'vs_historical_pct': 8.5,
        'mape': 6.2
    }
    
    historical_data = {
        'avg_sales': 115.8
    }
    
    summary = generator.generate_forecast_summary(forecast_data, historical_data)
    print("=== Forecast Summary ===")
    print(summary)
    
    # Example anomaly detection
    df = pd.DataFrame({
        'date': pd.date_range('2024-01-01', periods=100),
        'sales': np.random.normal(100, 15, 100)
    })
    # Add some anomalies
    df.loc[20, 'sales'] = 200
    df.loc[50, 'sales'] = 30
    
    anomalies = generator.detect_and_explain_anomalies(df)
    print("\n=== Anomaly Detection ===")
    print(anomalies['summary'])
