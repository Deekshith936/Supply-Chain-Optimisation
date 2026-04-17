import json
from src.config import SolverConfig, SolverBackend
from src.solvers import create_solver
from src.data_loader import load_all_local
from src.analysis import extract_shadow_prices

def main():
    print("Loading data from data/ ...", flush=True)
    inventory, forecasts, routes = load_all_local("data")
    print(f"Loaded {len(inventory)} items, {len(forecasts)} forecasts, {len(routes)} routes.", flush=True)

    print("\nInitializing OR-Tools Solver...", flush=True)
    solver = create_solver(SolverBackend.ORTOOLS, config=SolverConfig(verbose=False))
    
    print("Optimizing...", flush=True)
    # Using horizon of 4 periods since our sample forecast data covers 4 periods
    result = solver.optimize(inventory, forecasts, routes, planning_horizon=4)
    
    print(f"\nStatus: {result.status}", flush=True)
    if result.status != "OPTIMAL" and result.status != "FEASIBLE":
        return
        
    print(f"Objective Value (Total Cost): ${result.objective_value:,.2f}", flush=True)
    print(f"Solve Time: {result.solve_time_seconds:.4f} seconds", flush=True)
    
    print("\n--- Optimized Orders (First 10) ---", flush=True)
    for (item, period), qty in list(result.orders.items())[:10]:
        print(f"  Period {period} | Item {item}: {qty:,.2f} units", flush=True)

    if not result.orders:
        print("  (No orders placed, initial inventory covered demand)", flush=True)

    print("\n--- Ending Inventory Levels (First 10) ---", flush=True)
    for (item, period), lvl in list(result.inventory_levels.items())[:10]:
        print(f"  Period {period} | Item {item}: {lvl:,.2f} units", flush=True)

    print("\n--- Expected Stockouts ---", flush=True)
    if result.stockouts:
        for (item, period), qty in result.stockouts.items():
            print(f"  Period {period} | Item {item}: {qty:,.2f} units", flush=True)
    else:
        print("  None. 100% of demand met.", flush=True)

    print("\n--- Shadow Pricing Extract (Top 5 Binding Constraints) ---", flush=True)
    shadow = extract_shadow_prices(result)
    for constraint_name in shadow.binding_constraints[:5]:
        print(f"  {constraint_name}: ${shadow.prices[constraint_name]:.2f}", flush=True)

if __name__ == "__main__":
    main()
