from huggingface_hub import upload_folder
upload_folder(
    folder_path="./Llama-3.1-8B-Instruct-4bit",
    repo_id="Dhana8907/Llama-3.1-8B-Instruct-4bit",
    repo_type="model"
)
