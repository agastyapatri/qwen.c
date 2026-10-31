import token
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
import torch
import os


if __name__ == "__main__":
    model_name: str = "Qwen/Qwen2.5-0.5B"
    ref_sentence_1: str = "Hello"
    ref_sentence_2: str = "Hello, this is a test of the qwen tokenizer"
    ref_sentence_3: str = "Has this sentence been tokenized?"
    ref_sentence_4: str = "Thou hast made me endless, such is thy pleasure"
    ref_sentences: list[str] = [
        ref_sentence_1,
        ref_sentence_2,
        ref_sentence_3,
        ref_sentence_4,
    ]
    local_model_path = os.path.abspath("src/assets/")
    output_dump_dir = os.path.abspath("reference/intermediate_tensors")
    if not (os.path.exists(output_dump_dir)):
        os.makedirs(output_dump_dir)
    print("Loading Qwen/Qwen2.5-0.5B tokenizer and model...")

    # loading tokenzier locally
    tokenizer: AutoTokenizer = AutoTokenizer.from_pretrained(local_model_path)

    #   loading the model locally
    model = AutoModelForCausalLM.from_pretrained(
        local_model_path, local_files_only=True, torch_dtype="auto", device_map="cpu"
    )

    for i in range(len(ref_sentences)):
        prompt = ref_sentences[i]
        inputs = tokenizer(prompt, return_tensors="pt")

        print("Executing forward pass and capturing the intermediate tensors....")
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True, return_dict=True)
        hidden_states = outputs.hidden_states
        print(f"\nCaptured {len(hidden_states)} intermediate tensor blocks")
        # Save embedding layer
        torch.save(
            hidden_states[0],
            os.path.join(output_dump_dir, f"prompt{i + 1}_layer_00_embeddings.pt"),
        )
        print(f"Saved Layer 0 (Embeddings) - Shape: {hidden_states[0].shape}")

        # Loop and save each individual block layer output
        for layer_idx, layer_tensor in enumerate(hidden_states[1:], start=1):
            filename = f"prompt{i + 1}_layer_{layer_idx:02d}_output.pt"
            file_path = os.path.join(output_dump_dir, filename)

            # Dump tensor to disk
            torch.save(layer_tensor, file_path)
            print(f"Saved {filename} - Shape: {layer_tensor.shape}")

        print(
            f"\nSuccess! All intermediate tensors successfully dumped to '{output_dump_dir}'"
        )
    ref_sentences_dict = {i + 1: ref_sentences[i] for i in range(len(ref_sentences))}
    with open(
        os.path.join(output_dump_dir, "prompts.json"), "w", encoding="utf-8"
    ) as file:
        json.dump(ref_sentences_dict, file, indent=4, ensure_ascii=False)
