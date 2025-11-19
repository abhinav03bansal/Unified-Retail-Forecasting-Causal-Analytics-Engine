"""
Prescriptive Analytics Optimizer
Generates optimal pricing, promotion, and inventory recommendations
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from loguru import logger
import yaml
from scipy.optimize import minimize


class PrescriptiveOptimizer:
    """
    Optimization engine for retail decision support
    """
    
    def __init__(self, config_path: str = "config/config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.constraints = self.config['prescriptive']['constraints']
    
    def optimize_price(self, current_price: float, elasticity: float,
                      cost: float, current_sales: float,
                      margin_target: Optional[float] = None) -> Dict:
        """
        Find revenue-maximizing price
        
        Args:
            current_price: Current price point
            elasticity: Price elasticity of demand
            cost: Product cost
            current_sales: Current sales volume
            margin_target: Target margin (optional)
        
        Returns:
            Optimal pricing recommendation
        """
        logger.info("Optimizing price...")
        
        min_price = max(cost * 1.1, self.constraints['price']['min'])
        max_price = self.constraints['price']['max']
        
        def revenue_func(price):
            # Q = Q0 * (P/P0)^elasticity
            quantity = current_sales * (price / current_price) ** elasticity
            revenue = price * quantity
            return -revenue  # Negative because we minimize
        
        def profit_func(price):
            quantity = current_sales * (price / current_price) ** elasticity
            profit = (price - cost) * quantity
            return -profit
        
        # Use profit maximization as default
        result = minimize(
            profit_func,
            x0=current_price,
            bounds=[(min_price, max_price)],
            method='L-BFGS-B'
        )
        
        optimal_price = result.x[0]
        
        # Calculate expected impact
        expected_sales = current_sales * (optimal_price / current_price) ** elasticity
        expected_revenue = optimal_price * expected_sales
        expected_profit = (optimal_price - cost) * expected_sales
        
        current_revenue = current_price * current_sales
        current_profit = (current_price - cost) * current_sales
        
        recommendation = {
            'optimal_price': round(optimal_price, 2),
            'current_price': round(current_price, 2),
            'price_change': round(optimal_price - current_price, 2),
            'price_change_pct': round((optimal_price - current_price) / current_price * 100, 2),
            'expected_sales': round(expected_sales, 2),
            'expected_revenue': round(expected_revenue, 2),
            'expected_profit': round(expected_profit, 2),
            'revenue_lift': round((expected_revenue - current_revenue) / current_revenue * 100, 2),
            'profit_lift': round((expected_profit - current_profit) / current_profit * 100, 2),
            'margin_pct': round((optimal_price - cost) / optimal_price * 100, 2)
        }
        
        logger.info(f"Optimal price: ${optimal_price:.2f} (current: ${current_price:.2f})")
        return recommendation
    
    def recommend_promotion(self, current_sales: float, promotion_uplift: float,
                          promotion_cost: float, margin: float,
                          days_since_last_promo: int = 30) -> Dict:
        """
        Determine whether to run promotion
        
        Args:
            current_sales: Baseline sales
            promotion_uplift: Expected uplift from promotion (%)
            promotion_cost: Cost to run promotion
            margin: Profit margin per unit
            days_since_last_promo: Days since last promotion
        
        Returns:
            Promotion recommendation
        """
        logger.info("Evaluating promotion recommendation...")
        
        # Calculate incremental profit
        incremental_sales = current_sales * promotion_uplift
        incremental_profit = incremental_sales * margin
        net_profit = incremental_profit - promotion_cost
        
        roi = (net_profit / promotion_cost * 100) if promotion_cost > 0 else 0
        
        # Decision rules
        min_roi = self.constraints['promotion']['min_roi']
        min_days_between = self.constraints['promotion']['min_days_between']
        
        should_run = (
            roi >= (min_roi - 1) * 100 and 
            days_since_last_promo >= min_days_between
        )
        
        recommendation = {
            'should_run_promotion': should_run,
            'expected_incremental_sales': round(incremental_sales, 2),
            'expected_incremental_profit': round(incremental_profit, 2),
            'promotion_cost': round(promotion_cost, 2),
            'net_profit': round(net_profit, 2),
            'roi_pct': round(roi, 2),
            'days_since_last_promo': days_since_last_promo,
            'recommendation_reason': self._get_promo_reason(should_run, roi, min_roi, 
                                                           days_since_last_promo, min_days_between)
        }
        
        logger.info(f"Promotion recommendation: {'RUN' if should_run else 'SKIP'} (ROI: {roi:.1f}%)")
        return recommendation
    
    def _get_promo_reason(self, should_run: bool, roi: float, min_roi: float,
                         days_since: int, min_days: int) -> str:
        """Generate recommendation reason"""
        if should_run:
            return f"ROI of {roi:.1f}% exceeds threshold and {days_since} days elapsed"
        else:
            if roi < (min_roi - 1) * 100:
                return f"ROI of {roi:.1f}% below threshold of {(min_roi-1)*100:.0f}%"
            else:
                return f"Only {days_since} days since last promo (min: {min_days})"
    
    def optimize_inventory(self, forecast_demand: List[float],
                          lead_time_days: int = 7,
                          service_level: float = 0.95,
                          current_inventory: int = 0) -> Dict:
        """
        Calculate optimal inventory levels
        
        Args:
            forecast_demand: List of daily demand forecasts
            lead_time_days: Supplier lead time
            service_level: Target service level
            current_inventory: Current inventory level
        
        Returns:
            Inventory recommendation
        """
        logger.info("Calculating optimal inventory...")
        
        # Average daily demand
        avg_demand = np.mean(forecast_demand)
        std_demand = np.std(forecast_demand)
        
        # Lead time demand
        lead_time_demand = avg_demand * lead_time_days
        lead_time_std = std_demand * np.sqrt(lead_time_days)
        
        # Safety stock (using z-score for service level)
        from scipy.stats import norm
        z_score = norm.ppf(service_level)
        safety_stock = z_score * lead_time_std
        
        # Reorder point
        reorder_point = lead_time_demand + safety_stock
        
        # Order quantity (simple EOQ proxy)
        review_period_days = 14
        order_quantity = avg_demand * review_period_days + safety_stock
        
        # Should order?
        should_order = current_inventory <= reorder_point
        order_amount = max(0, order_quantity - current_inventory) if should_order else 0
        
        recommendation = {
            'current_inventory': int(current_inventory),
            'reorder_point': int(reorder_point),
            'safety_stock': int(safety_stock),
            'optimal_order_quantity': int(order_quantity),
            'should_order': should_order,
            'order_amount': int(order_amount),
            'avg_daily_demand': round(avg_demand, 2),
            'forecast_period_days': len(forecast_demand),
            'service_level_target': service_level
        }
        
        logger.info(f"Inventory recommendation: Order {order_amount} units (current: {current_inventory})")
        return recommendation
    
    def generate_comprehensive_recommendation(self, 
                                            forecast: pd.DataFrame,
                                            current_state: Dict,
                                            causal_insights: Dict) -> Dict:
        """
        Generate comprehensive prescriptive recommendation
        
        Args:
            forecast: Forecast DataFrame
            current_state: Current business state
            causal_insights: Causal analysis results
        
        Returns:
            Comprehensive recommendation package
        """
        logger.info("Generating comprehensive recommendation...")
        
        # Price optimization
        price_rec = self.optimize_price(
            current_price=current_state.get('price', 20.0),
            elasticity=causal_insights.get('price_elasticity', -1.2),
            cost=current_state.get('cost', 12.0),
            current_sales=current_state.get('sales', 100.0)
        )
        
        # Promotion recommendation
        promo_rec = self.recommend_promotion(
            current_sales=current_state.get('sales', 100.0),
            promotion_uplift=causal_insights.get('promotion_uplift', 0.15),
            promotion_cost=current_state.get('promo_cost', 500.0),
            margin=current_state.get('margin', 8.0),
            days_since_last_promo=current_state.get('days_since_promo', 30)
        )
        
        # Inventory optimization
        forecast_demand = forecast['prediction'].tolist() if 'prediction' in forecast else [100] * 30
        
        inventory_rec = self.optimize_inventory(
            forecast_demand=forecast_demand,
            lead_time_days=self.constraints['inventory']['lead_time_days'],
            service_level=self.constraints['inventory']['service_level'],
            current_inventory=current_state.get('inventory', 0)
        )
        
        # Consolidated recommendation
        recommendation = {
            'pricing': price_rec,
            'promotion': promo_rec,
            'inventory': inventory_rec,
            'forecast_summary': {
                'horizon_days': len(forecast_demand),
                'avg_daily_forecast': round(np.mean(forecast_demand), 2),
                'total_forecast': round(np.sum(forecast_demand), 2)
            },
            'action_priority': self._prioritize_actions(price_rec, promo_rec, inventory_rec),
            'timestamp': pd.Timestamp.now().isoformat()
        }
        
        logger.info("Comprehensive recommendation generated")
        return recommendation
    
    def _prioritize_actions(self, price_rec: Dict, promo_rec: Dict, 
                           inventory_rec: Dict) -> List[str]:
        """Prioritize recommended actions"""
        actions = []
        
        # High priority: Inventory stockouts
        if inventory_rec['should_order'] and inventory_rec['current_inventory'] < inventory_rec['safety_stock']:
            actions.append("URGENT: Order inventory to avoid stockout")
        
        # High priority: Profitable promotions
        if promo_rec['should_run_promotion'] and promo_rec['roi_pct'] > 50:
            actions.append("HIGH: Run promotion (high ROI expected)")
        
        # Medium priority: Price optimization
        if abs(price_rec['price_change_pct']) > 5 and price_rec['profit_lift'] > 10:
            actions.append("MEDIUM: Adjust pricing for profit optimization")
        
        # Low priority: Regular inventory orders
        if inventory_rec['should_order']:
            actions.append("LOW: Routine inventory replenishment")
        
        return actions if actions else ["MAINTAIN: Continue current strategy"]


def main():
    """Example usage"""
    import json
    
    optimizer = PrescriptiveOptimizer()
    
    # Example forecast
    forecast = pd.DataFrame({
        'prediction': [110, 115, 120, 118, 125, 130] + [120] * 24
    })
    
    # Current state
    current_state = {
        'price': 19.99,
        'cost': 12.00,
        'sales': 100.0,
        'margin': 7.99,
        'inventory': 500,
        'days_since_promo': 25,
        'promo_cost': 800.0
    }
    
    # Causal insights
    causal_insights = {
        'price_elasticity': -1.35,
        'promotion_uplift': 0.18
    }
    
    # Generate recommendation
    recommendation = optimizer.generate_comprehensive_recommendation(
        forecast=forecast,
        current_state=current_state,
        causal_insights=causal_insights
    )
    
    print("\n=== PRESCRIPTIVE RECOMMENDATION ===")
    print(json.dumps(recommendation, indent=2))


if __name__ == "__main__":
    main()
