import json
import os
import numpy as np
from transformers import AutoTokenizer

def hitung_distribusi_token(file_jsonl, repo_tokenizer):
    print(f"[-] Memuat tokenizer dari repo: {repo_tokenizer}...")
    try:
        # Menggunakan tokenizer resmi sesuai konfigurasi model Qwen milikmu
        tokenizer = AutoTokenizer.from_pretrained(repo_tokenizer, trust_remote_code=True)
    except Exception as e:
        print(f"[❌] Gagal memuat tokenizer: {e}")
        return

    if not os.path.exists(file_jsonl):
        print(f"[❌] Berkas data tidak ditemukan di jalur: {file_jsonl}")
        return

    list_panjang_token = []
    print(f"[-] Membaca berkas dataset: {file_jsonl}...")

    with open(file_jsonl, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            
            data = json.loads(line)
            messages = data.get("messages", [])
            
            # Menggabungkan seluruh isi konten system, user, dan assistant menjadi satu teks panjang
            full_text = ""
            for msg in messages:
                full_text += f"{msg.get('role', '')} {msg.get('content', '')} "
            
            # Menghitung token menggunakan fungsi bawaan tokenizer Qwen
            token_ids = tokenizer.encode(full_text)
            list_panjang_token.append(len(token_ids))

    if not list_panjang_token:
        print("[⚠️] Tidak ada data token yang berhasil diproses.")
        return

    # ══════════════════════════════════════════════════════════════════════════
    #  ANALISIS STATISTIK DISTRIBUSI TOKEN
    # ══════════════════════════════════════════════════════════════════════════
    max_token = max(list_panjang_token)
    min_token = min(list_panjang_token)
    mean_token = np.mean(list_panjang_token)
    
    # Menghitung persentil penting untuk penentuan batas aman max_length
    p90 = np.percentile(list_panjang_token, 90)
    p95 = np.percentile(list_panjang_token, 95)
    p99 = np.percentile(list_panjang_token, 99)

    print("\n" + "="*50)
    print(f"📊 HASIL ANALISIS TOKEN: {os.path.basename(file_jsonl)}")
    print("="*50)
    print(f"• Total Baris Data     : {len(list_panjang_token)} sampel")
    print(f"• Token Paling Pendek  : {min_token} token")
    print(f"• Token Paling Panjang : {max_token} token")
    print(f"• Rata-rata (Mean)     : {mean_token:.2f} token")
    print("-"*50)
    print(f"• Persentil 90% (P90)   : {int(p90)} token (90% data berada di bawah ini)")
    print(f"• Persentil 95% (P95)   : {int(p95)} token (95% data berada di bawah ini)")
    print(f"• Persentil 99% (P99)   : {int(p99)} token (99% data aman dari truncation)")
    print("="*50)
    
    # Rekomendasi Taktis untuk setelan di notebook Unsloth
    print("\n💡 REKOMENDASI STRATEGIS UNTUK MAX_LENGTH:")
    if max_token <= 1024:
        print("   Set max_length = 1024 (Hemat VRAM, sangat disarankan jika P99 < 1024)")
    elif max_token <= 2048:
        print("   Set max_length = 2048 (Standar ideal untuk dataset teks RAG menengah)")
    else:
        # Pembulatan ke kelipatan 512 terdekat di atas P99 demi efisiensi memory alignment GPU
        recom_pow = int(np.ceil(p99 / 512) * 512)
        print(f"   Set max_length = {recom_pow} (Sesuai dengan distribusi P99 dataset-mu)")
    print("="*50)

if __name__ == "__main__":
# SFT MKN1
#    folder_sft = "data/sft_convert_toon"
#   files_target = [
#       f"{folder_sft}/train_sft.jsonl",
#       f"{folder_sft}/val_sft.jsonl",
#       f"{folder_sft}/eval_sft.jsonl"
#   ]

#SFT MKN2
    folder_sft = "data/sft_mkn2"
    files_target = [
        f"{folder_sft}/train.jsonl",
        f"{folder_sft}/val.jsonl",
        f"{folder_sft}/test.jsonl"
    ]
    
    # Model Hugging Face tujuan proyekmu
    model_repo = "alvinrifky/Qwen3.5-9B-AITF-CPT"
    
    print("="*60)
    print(f"🚀 MEMULAI AUDIT DISTRIBUSI TOKEN UNTUK 3 FILE DATASET")
    print("="*60)

    # Lakukan perulangan untuk memproses setiap berkas secara bergantian
    for file_path in files_target:
        hitung_distribusi_token(file_path, model_repo)
        print("\n" + "."*60 + "\n") # Pembatas visual antar hasil analisis file

    print("[🎯] Semua berkas berhasil dianalisis. Silakan tentukan max_length terbaikmu!")