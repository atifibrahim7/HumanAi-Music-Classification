#!/usr/bin/env python3
"""
Script to execute only the necessary cells for the hyperparameter ablation study.
"""

import json
import subprocess
import sys
import os

def execute_notebook_cells(notebook_path, cell_indices):
    """Execute specific cells from a Jupyter notebook."""
    
    # Read the notebook
    with open(notebook_path, 'r') as f:
        nb = json.load(f)
    
    print(f"Executing {len(cell_indices)} cells from {notebook_path}...")
    print("="*80)
    
    for idx in cell_indices:
        if idx >= len(nb['cells']):
            print(f"  ⚠ Cell {idx} does not exist (notebook has {len(nb['cells'])} cells)")
            continue
            
        cell = nb['cells'][idx]
        cell_type = cell['cell_type']
        
        if cell_type == 'code':
            source = ''.join(cell['source'])
            print(f"\n{'='*80}")
            print(f"Executing Cell {idx} ({cell_type})")
            print(f"{'='*80}")
            print(f"Source preview: {source[:100]}...")
            
            try:
                # Execute the cell code
                exec(compile(source, f'<cell_{idx}>', 'exec'), globals())
                print(f"✓ Cell {idx} executed successfully")
            except Exception as e:
                print(f"✗ Cell {idx} failed: {e}")
                import traceback
                traceback.print_exc()
        else:
            print(f"  ⊘ Cell {idx} is {cell_type} (skipped)")
    
    print(f"\n{'='*80}")
    print("Execution complete!")
    print("="*80)

if __name__ == '__main__':
    notebook_path = 'GenAI-Project.ipynb'
    
    # Necessary cells for ablation study (in order)
    # Cell 1: Configuration
    # Cell 2: Optuna configuration
    # Cell 92: Objective function definition
    # Cell 93: Study runner
    # Cells 94-100: Analysis and visualization
    
    necessary_cells = [1, 2, 92, 93, 94, 95, 96, 97, 98, 99, 100]
    
    # Filter to only code cells that exist
    with open(notebook_path, 'r') as f:
        nb = json.load(f)
    
    code_cells = []
    for idx in necessary_cells:
        if idx < len(nb['cells']):
            cell = nb['cells'][idx]
            if cell['cell_type'] == 'code':
                code_cells.append(idx)
    
    print(f"Found {len(code_cells)} code cells to execute: {code_cells}")
    
    # Note: Direct execution might not work well due to dependencies
    # Better to use Jupyter's execution environment
    print("\n⚠ Note: This script attempts direct execution.")
    print("   For best results, run these cells in Jupyter notebook:")
    print(f"   Cells: {', '.join(map(str, necessary_cells))}")
    print("\n   Or use: jupyter nbconvert --execute --to notebook --inplace GenAI-Project.ipynb")
    
    # Try to execute anyway
    try:
        execute_notebook_cells(notebook_path, code_cells)
    except Exception as e:
        print(f"\n✗ Execution failed: {e}")
        print("\nPlease run the cells manually in Jupyter notebook:")
        print(f"   Execute cells: {', '.join(map(str, necessary_cells))}")


