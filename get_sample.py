import json
import os
import random

def get_text_from_content(content):
    """Helper untuk mengekstrak teks dari format List of Dicts (Multimodal) atau string"""
    if isinstance(content, str):
        return content
    elif isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                return item.get("text", "")
    return ""

# === KONFIGURASI DIREKTORI ===
input_folder = "data/sft_multitask"
output_folder = "data/sft_mini_test"

os.makedirs(output_folder, exist_ok=True)

# Konfigurasi jumlah total sampel yang diinginkan per berkas
# Nilai total akan dibagi 2 secara otomatis (50% Bansos, 50% Gambar)
dataset_configs = {
    "train_sft.jsonl": 100,  # Menghasilkan 50 Bansos + 50 Gambar
    "val_sft.jsonl":   20,   # Menghasilkan 10 Bansos + 10 Gambar
    "eval_sft.jsonl":  20    # Menghasilkan 10 Bansos + 10 Gambar
}

print("=== MEMBUAT SUBSET DATASET MINI UNTUK UJI COBA PIPELINE TRAIN ===\n")

for file_name, total_sample_size in dataset_configs.items():
    file_path = os.path.join(input_folder, file_name)
    output_path = os.path.join(output_folder, file_name)
    
    if not os.path.exists(file_path):
        print(f"[⚠️ WARNING] Berkas {file_path} tidak ditemukan, dilewati.")
        continue
        
    bansos_pool = []
    gambar_pool = []
    
    # 1. Baca data dari dataset gabungan penuh dan pisahkan berdasarkan token task
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            
            # Ekstrak teks system prompt untuk mendeteksi jenis task
            system_text = get_text_from_content(data["messages"][0]["content"])
            
            if "[TASK_KLASIFIKASI_BANTUAN]" in system_text:
                bansos_pool.append(data)
            elif "[TASK_VALIDATOR_RUMAH]" in system_text:
                gambar_pool.append(data)
                
    # 2. Tentukan kuota masing-masing task agar seimbang (50:50)
    quota_per_task = total_sample_size // 2
    
    # Ambil sampel secara acak (menggunakan min() untuk proteksi aman jika data asli kurang dari kuota)
    random.seed(42)
    sampled_bansos = random.sample(bansos_pool, min(quota_per_task, len(bansos_pool)))
    sampled_gambar = random.sample(gambar_pool, min(quota_per_task, len(gambar_pool)))
    
    # 3. Gabungkan kembali subset data tersebut
    mini_dataset = sampled_bansos + sampled_gambar
    
    # Kocok (shuffle) urutannya agar urutan task acak merata di dalam batch
    random.shuffle(mini_dataset)
    
    # 4. Simpan ke folder mini test
    with open(output_path, "w", encoding="utf-8") as f_out:
        for item in mini_dataset:
            f_out.write(json.dumps(item, ensure_ascii=False) + "\n")
            
    print(f"[✅ SUCCESS] {file_name} -> Berhasil mengambil {len(sampled_bansos)} Bansos & {len(sampled_gambar)} Gambar (Total: {len(mini_dataset)} baris).")

print(f"\n=== PROSES SELESAI ===")
print(f"Dataset berukuran mini berhasil dialokasikan di folder: {output_folder}")
print("Kamu bisa langsung mendaftarkan path folder ini ke 'dataset_info.json' untuk pengetesan awal!")