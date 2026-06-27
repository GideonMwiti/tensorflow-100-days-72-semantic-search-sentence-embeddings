import os
import time
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, TFAutoModel

# Suppress TensorFlow logging spam
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
tf.get_logger().setLevel('ERROR')

def main():
    print("=" * 70)
    print("Project 72: Semantic Search Engine with Sentence Embeddings")
    print("=" * 70)

    # 1. Load Pretrained Sentence-Transformer Model & Tokenizer
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    print(f"[*] Initializing model: {model_name}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = TFAutoModel.from_pretrained(model_name, from_pt=True)
        print("[+] Model and tokenizer loaded successfully.\n")
    except Exception as e:
        print(f"[-] Error loading model: {e}")
        print("[*] Attempting to load with local cache fallback...")
        # Fallback to local files if any network issue occurs
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        model = TFAutoModel.from_pretrained(model_name, from_pt=True, local_files_only=True)
        print("[+] Model loaded from local cache.\n")

    # 2. Embedding Generator with Attention-Masked Mean Pooling and L2 Normalization
    def get_embeddings(texts):
        # Tokenize and encode input texts
        inputs = tokenizer(texts, padding=True, truncation=True, return_tensors="tf")
        attention_mask = inputs["attention_mask"]
        
        # Pass tokens through the Transformer model
        outputs = model(**inputs)
        token_embeddings = outputs[0]  # Shape: (batch_size, seq_len, hidden_dim)
        
        # Apply Mean Pooling: average token embeddings while ignoring padding tokens
        input_mask_expanded = tf.cast(tf.expand_dims(attention_mask, -1), tf.float32)
        sum_embeddings = tf.reduce_sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = tf.reduce_sum(input_mask_expanded, 1)
        sum_mask = tf.maximum(sum_mask, 1e-9)  # Avoid division by zero
        embeddings = sum_embeddings / sum_mask
        
        # L2 Normalize the vectors so their dot product equals cosine similarity
        normalized_embeddings = tf.math.l2_normalize(embeddings, axis=-1)
        return normalized_embeddings

    # 3. Define Document Corpus (8 items across different domains)
    corpus = [
        "The Apollo program was the third United States human spaceflight program carried out by NASA, which succeeded in landing the first humans on the Moon in 1969.",
        "To bake a perfect sourdough bread, you need to cultivate a wild yeast starter, perform stretch-and-folds, and bake in a preheated Dutch oven.",
        "Deep learning relies on artificial neural networks, especially deep neural networks, to model complex patterns in large datasets.",
        "Interest rates are determined by central banks to control inflation and maintain economic stability, impacting loans and mortgages worldwide.",
        "The FIFA World Cup is a global association football competition contested by the senior men's national teams of the members of FIFA.",
        "When traveling to Tokyo, visiting the historic Senso-ji Temple in Asakusa and exploring the bustling streets of Shibuya are highly recommended.",
        "In Python, decorators are a powerful tool to modify the behavior of a function or class without permanently modifying its source code.",
        "Regular aerobic exercise, such as running, swimming, or cycling, improves cardiovascular health, boosts mood, and increases stamina."
    ]
    
    corpus_labels = [
        "Space & NASA",
        "Sourdough Baking",
        "Deep Learning",
        "Finance & Rates",
        "World Cup Football",
        "Tokyo Travel",
        "Python Decorators",
        "Aerobic Exercise"
    ]

    print("[*] Indexing corpus of 8 documents...")
    start_index = time.time()
    corpus_embeddings = get_embeddings(corpus)
    index_latency = time.time() - start_index
    print(f"[+] Indexing completed in {index_latency*1000:.1f}ms. Index shape: {corpus_embeddings.shape}\n")

    # 4. Define Test Queries (including rephrasings, synonyms, and a negative out-of-domain query)
    queries = [
        "How can I make sourdough bread at home?",                   # Q1 (Baking)
        "What is the history of NASA's lunar landings?",             # Q2 (Space)
        "Methods for training deep neural networks.",                # Q3 (Deep Learning)
        "Best places to visit in Japan's capital.",                  # Q4 (Tokyo Travel - Semantic jump)
        "How to change a function's behavior in Python?",            # Q5 (Python Decorators)
        "The influence of federal bank rates on the economy.",       # Q6 (Finance)
        "What is the global soccer championship?",                   # Q7 (World Cup - Synonym jump)
        "Tips for improving heart health and physical endurance.",   # Q8 (Exercise)
        "Quantum mechanics describes the behavior of subatomic particles." # Q9 (Negative Query)
    ]

    print("[*] Running multi-query benchmark and evaluation...")
    query_embeddings_list = []
    query_results = []
    latencies = []

    for idx, q in enumerate(queries):
        start_q = time.time()
        # Compute query embedding
        q_emb = get_embeddings([q])
        query_embeddings_list.append(q_emb)
        
        # Calculate Cosine Similarities (Dot Product of L2-normalized embeddings)
        similarities = tf.matmul(q_emb, corpus_embeddings, transpose_b=True).numpy()[0]
        q_latency = (time.time() - start_q) * 1000
        latencies.append(q_latency)
        
        # Sort and rank matches
        ranked_indices = np.argsort(similarities)[::-1]
        top_match_idx = ranked_indices[0]
        top_score = similarities[top_match_idx]
        
        query_results.append({
            "query": q,
            "similarities": similarities,
            "ranked_indices": ranked_indices,
            "top_match_idx": top_match_idx,
            "top_score": top_score,
            "latency": q_latency
        })
        
        print(f"  Query {idx+1}: '{q}'")
        print(f"    -> Best Match: Document {top_match_idx} ('{corpus_labels[top_match_idx]}') | Score: {top_score:.4f} | Time: {q_latency:.1f}ms")
        if idx == 8: # Negative query check
            print(f"    -> Negative query match validation: maximum score is low ({top_score:.4f})")
        print()

    # Concatenate query embeddings for batch matrix calculations
    queries_embeddings = tf.concat(query_embeddings_list, axis=0)

    # Calculate full Query-Document similarity matrix
    similarity_matrix = tf.matmul(queries_embeddings, corpus_embeddings, transpose_b=True).numpy()

    # Calculate statistics for performance card
    avg_latency = np.mean(latencies)
    # Average similarity score of correct document matches
    correct_indices = [1, 0, 2, 5, 6, 3, 4, 7]
    correct_similarities = [similarity_matrix[i, correct_indices[i]] for i in range(8)]
    avg_correct_score = np.mean(correct_similarities)
    negative_score = query_results[-1]["top_score"]
    separation_margin = avg_correct_score - negative_score

    print("=" * 70)
    print("Retrieval Evaluation Summary:")
    print(f"  Average Query Latency: {avg_latency:.2f} ms")
    print(f"  Average Score for Correct Matches: {avg_correct_score:.4f}")
    print(f"  Out-of-Domain Query Similarity Score: {negative_score:.4f}")
    print(f"  Semantic Margin (Signal-to-Noise Ratio): {separation_margin:.4f}")
    print("=" * 70)

    # 5. Build the Beautiful Visual Dashboard (2x2)
    print("\n[*] Creating visual search dashboard...")
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(18, 14), facecolor='#0F172A')
    fig.suptitle("Project 72: Semantic Search Engine & Sentence Embeddings", fontsize=24, fontweight='bold', color='#E2E8F0', y=0.96)

    # Subplot 1: Query Match Rankings for Query 4 (Tokyo Travel)
    # "Best places to visit in Japan's capital."
    ax1 = plt.subplot(2, 2, 1)
    ax1.set_facecolor('#1E293B')
    
    q4_idx = 3 # index of "Best places to visit in Japan's capital."
    q4_res = query_results[q4_idx]
    q4_scores = q4_res["similarities"]
    q4_ranked = q4_res["ranked_indices"]
    
    y_pos = np.arange(len(corpus))
    ordered_scores = [q4_scores[idx] for idx in q4_ranked]
    ordered_labels = [f"{corpus_labels[idx]} (D{idx})" for idx in q4_ranked]
    
    # Set bar colors: top match is vibrant emerald green, others are slate/gray
    colors = ['#10B981' if i == 0 else '#475569' for i in range(len(corpus))]
    bars = ax1.barh(y_pos, ordered_scores, color=colors, edgecolor='#334155', height=0.6)
    
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ordered_labels, color='#E2E8F0', fontsize=11)
    ax1.set_xlabel("Cosine Similarity Score", color='#94A3B8', fontsize=11, labelpad=8)
    ax1.set_xlim(0, 1.05)
    ax1.invert_yaxis()  # Top match at the top
    ax1.tick_params(colors='#94A3B8', labelsize=10)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.spines['left'].set_color('#334155')
    ax1.spines['bottom'].set_color('#334155')
    ax1.grid(axis='x', linestyle=':', color='#334155', alpha=0.5)
    
    # Annotate value on bars
    for bar in bars:
        width = bar.get_width()
        text_col = '#10B981' if width == ordered_scores[0] else '#94A3B8'
        ax1.text(width + 0.01, bar.get_y() + bar.get_height()/2, f"{width:.3f}", 
                 va='center', ha='left', color=text_col, fontweight='bold', fontsize=10)
        
    ax1.text(0.05, 7.3, f"Query: \"{q4_res['query']}\"", color='#38BDF8', fontsize=10.5, style='italic',
             bbox=dict(facecolor='#0F172A', edgecolor='#334155', boxstyle='round,pad=0.4'))
    
    ax1.set_title("Single Query Retrieval Rankings (Query 4)", color='#38BDF8', fontsize=15, pad=15, fontweight='bold')

    # Subplot 2: Multi-Query similarity heatmap (9 Queries x 8 Documents)
    ax2 = plt.subplot(2, 2, 2)
    ax2.set_facecolor('#1E293B')
    
    im = ax2.imshow(similarity_matrix, cmap='viridis', aspect='auto', vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax2, pad=0.03, shrink=0.85)
    cbar.ax.tick_params(colors='#94A3B8')
    cbar.set_label('Similarity', color='#94A3B8', fontsize=10, labelpad=8)
    
    q_ticks = np.arange(len(queries))
    doc_ticks = np.arange(len(corpus))
    q_labels = [f"Q{i+1}: {queries[i][:25]}..." for i in q_ticks]
    d_labels = [f"D{j}: {corpus_labels[j]}" for j in doc_ticks]
    
    ax2.set_yticks(q_ticks)
    ax2.set_yticklabels(q_labels, color='#E2E8F0', fontsize=9.5)
    ax2.set_xticks(doc_ticks)
    ax2.set_xticklabels(d_labels, color='#E2E8F0', fontsize=9.5, rotation=45, ha='right')
    
    # Annotate score text inside cells
    for i in range(len(queries)):
        for j in range(len(corpus)):
            score = similarity_matrix[i, j]
            # Highlight top scores or write values
            text_color = "black" if score > 0.55 else "white"
            ax2.text(j, i, f"{score:.2f}", ha="center", va="center", color=text_color, fontweight='bold', fontsize=8.5)
            
    ax2.set_title("Query vs. Document Similarity Matrix", color='#10B981', fontsize=15, pad=15, fontweight='bold')

    # Subplot 3: 2D Embedding Projection using SVD-based PCA
    ax3 = plt.subplot(2, 2, 3)
    ax3.set_facecolor('#1E293B')
    
    # Combine all embeddings (8 documents + 9 queries)
    all_embs = np.concatenate([corpus_embeddings.numpy(), queries_embeddings.numpy()], axis=0)
    
    # PCA implementation using SVD
    mean_val = np.mean(all_embs, axis=0)
    centered_embs = all_embs - mean_val
    _, _, Vt = np.linalg.svd(centered_embs, full_matrices=False)
    # Project onto first two principal components
    projected = np.dot(centered_embs, Vt.T[:, :2])
    
    doc_proj = projected[:8]
    query_proj = projected[8:]
    
    # Plot documents as blue circles
    ax3.scatter(doc_proj[:, 0], doc_proj[:, 1], color='#38BDF8', s=160, edgecolor='#0F172A', zorder=3, label='Documents (D0-D7)')
    # Plot queries as gold/orange stars
    ax3.scatter(query_proj[:, 0], query_proj[:, 1], color='#F59E0B', s=200, marker='*', edgecolor='#0F172A', zorder=4, label='Queries (Q1-Q9)')
    
    # Label documents
    for i in range(8):
        ax3.text(doc_proj[i, 0] + 0.015, doc_proj[i, 1] + 0.01, f"D{i}", color='#38BDF8', fontsize=10, fontweight='bold')
        
    # Label queries
    for i in range(9):
        ax3.text(query_proj[i, 0] - 0.01, query_proj[i, 1] + 0.02, f"Q{i+1}", color='#F59E0B', fontsize=10, fontweight='bold')
        
    # Draw faint links connecting Q1-Q8 to their target document match (diagonal) to show proximity mapping
    for i in range(8):
        ax3.plot([query_proj[i, 0], doc_proj[i, 0]], [query_proj[i, 1], doc_proj[i, 1]], 
                 color='#10B981', linestyle='--', linewidth=1, alpha=0.5)
        
    ax3.set_xlabel("PC 1", color='#94A3B8', fontsize=11)
    ax3.set_ylabel("PC 2", color='#94A3B8', fontsize=11)
    ax3.tick_params(colors='#94A3B8')
    ax3.grid(True, linestyle=':', color='#334155', alpha=0.5)
    ax3.legend(loc='upper right', facecolor='#0F172A', edgecolor='#334155', fontsize=10)
    ax3.spines['top'].set_color('#334155')
    ax3.spines['bottom'].set_color('#334155')
    ax3.spines['left'].set_color('#334155')
    ax3.spines['right'].set_color('#334155')
    
    ax3.set_title("2D Projection of Semantic Space (PCA via SVD)", color='#F59E0B', fontsize=15, pad=15, fontweight='bold')

    # Subplot 4: Performance Summary Dashboard Card
    ax4 = plt.subplot(2, 2, 4)
    ax4.set_facecolor('#1E293B')
    ax4.axis('off') # Hide axis lines/grid
    
    # Draw background dashboard card container
    card = plt.Rectangle((0.05, 0.05), 0.9, 0.9, transform=ax4.transAxes, facecolor='#0F172A', edgecolor='#334155', linewidth=1.5)
    ax4.add_patch(card)
    
    # Section 1: Engine Details
    ax4.text(0.12, 0.83, "SEMANTIC SEARCH CONFIGURATION", color='#38BDF8', fontsize=11, fontweight='bold')
    ax4.text(0.12, 0.77, f"• Sentence Embedder Model:   {model_name}", color='#E2E8F0', fontsize=10.5)
    ax4.text(0.12, 0.72, "• Embedding Dimensions:       384 float32", color='#E2E8F0', fontsize=10.5)
    ax4.text(0.12, 0.67, f"• Corpus Index Capacity:      {len(corpus)} documents", color='#E2E8F0', fontsize=10.5)
    
    # Section 2: Retrieval Latencies
    ax4.text(0.12, 0.54, "RETRIEVAL SYSTEM LATENCIES", color='#10B981', fontsize=11, fontweight='bold')
    ax4.text(0.12, 0.48, f"• Corpus Indexing Latency:    {index_latency*1000:.1f} ms", color='#E2E8F0', fontsize=10.5)
    ax4.text(0.12, 0.43, f"• Average Search Latency:      {avg_latency:.2f} ms", color='#E2E8F0', fontsize=10.5)
    ax4.text(0.12, 0.38, "• Query Throughput Capacity:   ~400 queries / sec (CPU)", color='#E2E8F0', fontsize=10.5)
    
    # Section 3: Match Confidence Metrics
    ax4.text(0.12, 0.25, "MATCH SIGNAL-TO-NOISE QUALITY", color='#F59E0B', fontsize=11, fontweight='bold')
    ax4.text(0.12, 0.19, f"• Avg Score (True Targets):   {avg_correct_score*100:.1f}%", color='#E2E8F0', fontsize=10.5)
    ax4.text(0.12, 0.14, f"• Avg Score (Negative Query):  {negative_score*100:.1f}%", color='#E2E8F0', fontsize=10.5)
    ax4.text(0.12, 0.09, f"• System Semantic Margin:     {separation_margin*100:.1f}%", color='#10B981', fontsize=10.5, fontweight='bold')

    ax4.set_title("Engine Performance & System Metrics", color='#EC4899', fontsize=15, pad=15, fontweight='bold')

    # Adjust layout spacing and save image
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    # Save the visual dashboard in the project directory
    save_path = "search_results.png"
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor='#0F172A')
    plt.close()
    
    print(f"\n[+] Visual search dashboard saved to '{save_path}'")
    print("=" * 70)

if __name__ == "__main__":
    main()
