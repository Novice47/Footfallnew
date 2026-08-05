import os
import zipfile
import shutil

def package_project():
    project_dir = 'D:\\FootTrack_AI'
    zip_filename = 'FootTrack_AI_Project.zip'
    zip_filepath = os.path.join(project_dir, zip_filename)
    artifact_zip_path = r'C:\Users\aadit\.gemini\antigravity\brain\379eddb3-2bde-47d0-944f-5a7f40bb883c\FootTrack_AI_Project.zip'

    print(f"Creating release package {zip_filename}...")

    # Files & directories to include
    include_paths = [
        'data_ingestion.py',
        'model.py',
        'train.py',
        'app.py',
        'requirements.txt',
        'footfall_real_dataset.csv',
        'model_pipeline.pkl',
        'templates',
        'static'
    ]

    with zipfile.ZipFile(zip_filepath, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for item in include_paths:
            full_item_path = os.path.join(project_dir, item)
            if os.path.isfile(full_item_path):
                zipf.write(full_item_path, arcname=os.path.join('FootTrack_AI', item))
                print(f"  + Added file: {item}")
            elif os.path.isdir(full_item_path):
                for root, _, files in os.walk(full_item_path):
                    for file in files:
                        file_path = os.path.join(root, file)
                        rel_path = os.path.relpath(file_path, project_dir)
                        zipf.write(file_path, arcname=os.path.join('FootTrack_AI', rel_path))
                        print(f"  + Added dir asset: {rel_path}")

    print(f"Successfully generated {zip_filepath} ({os.path.getsize(zip_filepath) / 1024 / 1024:.2f} MB)")

    # Copy to artifact directory for easy download
    shutil.copy2(zip_filepath, artifact_zip_path)
    print(f"Copied release archive to artifact path: {artifact_zip_path}")

if __name__ == '__main__':
    package_project()
