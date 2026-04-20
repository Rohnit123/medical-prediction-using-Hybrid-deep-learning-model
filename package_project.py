import zipfile
import os

def create_shareable_zip():
    zip_filename = "Disease_Prediction_Project_Shareable.zip"
    
    # We include ONLY the essential files to run the app.
    # We EXCLUDE raw dataset folders and large zip files because the models 
    # are already trained and saved in the 'model' directory.
    includes = [
        "app.py",
        "requirements.txt",
        "README.md",
        "run_app.bat",
        "src",
        "model"
    ]
    
    print(f"Packaging project into {zip_filename}...")
    print("This will exclude the massive dataset files to make sharing easy.\n")
    
    with zipfile.ZipFile(zip_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for item in includes:
            if not os.path.exists(item):
                print(f"Warning: '{item}' not found, skipping.")
                continue
                
            if os.path.isfile(item):
                zipf.write(item, item)
                print(f"Added file: {item}")
            elif os.path.isdir(item):
                for root, dirs, files in os.walk(item):
                    # Skip python cache directories
                    if '__pycache__' in root:
                        continue
                    for file in files:
                        file_path = os.path.join(root, file)
                        zipf.write(file_path, file_path)
                print(f"Added directory: {item}/")
                
    print("\n" + "="*50)
    print("SUCCESS! The project has been packaged.")
    print(f"Filename: {zip_filename}")
    print("="*50)
    print("You can now share this ZIP file via pendrive, email, or Google Drive.")
    print("When your faculty unzips it, they just need to double-click 'run_app.bat' to start the app!")

if __name__ == "__main__":
    create_shareable_zip()
