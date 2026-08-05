import os
import sys

# Ensure current script directory is on sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_ingestion import compile_real_dataset
from model import FootTrackModelPipeline

def main():
    print("==================================================")
    print("      FootTrack AI Pipeline Execution             ")
    print("==================================================")
    
    # Step 1: Real Data Ingestion & Preprocessing
    dataset_path = 'footfall_real_dataset.csv'
    if os.path.exists('D:\\FootTrack_AI'):
        dataset_path = os.path.join('D:\\FootTrack_AI', 'footfall_real_dataset.csv')

    print(f"[1/2] Compiling real dataset into {dataset_path}...")
    compile_real_dataset()

    # Step 2: Machine Learning Model Training & Pipeline Serialization
    print(f"\n[2/2] Training ML models (Gradient Boosting, Random Forest, OLS)...")
    pipeline = FootTrackModelPipeline(dataset_path=dataset_path)
    pipeline.train_and_evaluate()

    print("\n[SUCCESS] FootTrack AI pipeline training and serialization completed!")

if __name__ == '__main__':
    main()
