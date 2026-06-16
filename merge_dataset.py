import json
import os
import random

TOKEN_BANSOS = "[TASK_KLASIFIKASI_BANTUAN]"
TOKEN_VISUAL = "[TASK_VALIDATOR_RUMAH]"

def get_text_from_content(content):
    """Helper untuk mengekstrak teks baik dari format string murni maupun List of Dicts (Multimodal)"""
    if isinstance(content, str):
        return content
    elif isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                return item.get("text", "")
    return ""

def inject_task_token(data, token):
    """Helper untuk menyuntikkan token ke dalam system prompt secara aman"""
    if "messages" in data and len(data["messages"]) > 0:
        system_msg = data["messages"][0]
        if system_msg.get("role") == "system":
            system_content = system_msg.get("content", "")
            
            # KONDISI 1: Jika berbentuk string biasa
            if isinstance(system_content, str):
                if token not in system_content:
                    system_msg["content"] = f"{token}\n{system_content}"
                    
            # KONDISI 2: Jika berbentuk List (Multimodal)
            elif isinstance(system_content, list):
                for item in system_content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        text_val = item.get("text", "")
                        if token not in text_val:
                            item["text"] = f"{token}\n{text_val}"
    return data

def get_all_bansos(filepath):
    """Mengambil SELURUH data bansos tanpa pembatasan kuota sampel"""
    samples_aspd = []
    samples_pkh = []
    samples_negatif = []
    
    if not os.path.exists(filepath):
        print(f"[⚠️ WARNING] File {filepath} tidak ditemukan!")
        return []
        
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            
            system_text = get_text_from_content(data["messages"][0]["content"])
            
            # Deteksi data Bansos
            if "AI Auditor" in system_text or TOKEN_BANSOS in system_text:
                # Pastikan token bansos ter-injeksi
                data = inject_task_token(data, TOKEN_BANSOS)
                
                assistant_text = get_text_from_content(data["messages"][2]["content"])
                
                # Pengelompokan kelas hanya untuk keperluan log statistik pencatatan
                is_aspd_eligible = "Asistensi Sosial Penyandang Disabilitas (ASPD),ELIGIBLE" in assistant_text
                is_pkh_eligible = "PKH Plus (Lanjut Usia 70+),ELIGIBLE" in assistant_text
                
                if is_aspd_eligible and not is_pkh_eligible:
                    samples_aspd.append(data)
                elif is_pkh_eligible and not is_aspd_eligible:
                    samples_pkh.append(data)
                elif not is_aspd_eligible and not is_pkh_eligible:
                    samples_negatif.append(data)
                    
    total_data = samples_aspd + samples_pkh + samples_negatif
    print(f"   [-] Bansos ditemukan -> Total: {len(total_data)} (ASPD: {len(samples_aspd)}, PKH+: {len(samples_pkh)}, Negatif: {len(samples_negatif)})")
    return total_data


def get_all_gambar(filepath):
    """Mengambil SELURUH data gambar tanpa pembatasan kuota dan menyuntikkan token"""
    samples_gambar = []
    
    if not os.path.exists(filepath):
        base_dir = os.path.dirname(filepath)
        base_name = os.path.basename(filepath)
        alt_name = base_name.replace("_sft.jsonl", ".jsonl") if "_sft.jsonl" in base_name else base_name.replace(".jsonl", "_sft.jsonl")
        alt_path = os.path.join(base_dir, alt_name)
        
        if os.path.exists(alt_path):
            filepath = alt_path
        else:
            print(f"   [⚠️ WARNING] File data gambar tidak ditemukan di {filepath}")
            return []
            
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            data = json.loads(line)
            
            system_text = get_text_from_content(data["messages"][0]["content"])
            
            # Deteksi data gambar/inspeksi material
            if "inspeksi material" in system_text or TOKEN_VISUAL in system_text:
                data = inject_task_token(data, TOKEN_VISUAL)
                samples_gambar.append(data)
                
    print(f"   [-] Gambar ditemukan -> Total: {len(samples_gambar)}")
    return samples_gambar


# === KONFIGURASI UTAMA DIREKTORI ===
folder_bansos = "data/sft_ready"
folder_bangunan = "data/sft_mkn2"
folder_output = "data/sft_multitask"  # Dipindahkan ke folder output utama training

os.makedirs(folder_output, exist_ok=True)

# Memproses ketiga file utama secara penuh
input_files = ["train_sft.jsonl", "val_sft.jsonl", "eval_sft.jsonl"]

print("=== GABUNG DATASET MULTITASK SECARA PENUH (TANPA BATASAN) ===\n")

for file_name in input_files:
    print(f"▶️ MEMPROSES BERKAS: {file_name}")
    
    file_bansos_path = os.path.join(folder_bansos, file_name)
    file_gambar_path = os.path.join(folder_bangunan, file_name)
    output_path = os.path.join(folder_output, file_name)
    
    # 1. Ambil seluruh data bansos yang ada
    all_bansos = get_all_bansos(file_bansos_path)
    
    # 2. Ambil seluruh data gambar yang ada
    all_gambar = get_all_gambar(file_gambar_path)
    
    if not all_bansos and not all_gambar:
        print(f"[❌ SKIP] Tidak ada data ditemukan untuk berkas {file_name}.\n")
        continue

    # 3. Gabungkan seluruhnya menjadi satu list
    final_full_dataset = all_bansos + all_gambar
    
    # 4. Acak (Shuffle) menyeluruh agar bercampur rata di setiap batch training
    random.seed(42)
    random.shuffle(final_full_dataset)
    
    # 5. Simpan ke berkas tujuan
    with open(output_path, "w", encoding="utf-8") as f_out:
        for item in final_full_dataset:
            f_out.write(json.dumps(item, ensure_ascii=False) + "\n")
            
    print(f"[✅ SUCCESS] Berhasil mengekspor {output_path}")
    print(f"   -> Total Gabungan: {len(final_full_dataset)} baris ({len(all_bansos)} Bansos + {len(all_gambar)} Gambar)\n")

print("=== PROSES SELESAI: DATASET GABUNGAN PENUH SIAP DI-TRAINING ===")