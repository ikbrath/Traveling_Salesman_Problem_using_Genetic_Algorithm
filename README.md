# Traveling_Salesman_Problem_using_Genetic Algorithm

1. Pendahuluan
Traveling Salesman Problem (TSP) adalah permasalahan optimasi yang sangat terkenal dalam bidang algoritma dan kecerdasan buatan. Intinya, seorang sales harus mengunjungi sejumlah kota satu kali saja dan kembali ke kota asal dengan total jarak perjalanan sependek mungkin.
Masalah ini termasuk dalam kategori NP-hard problem, yang berarti jumlah kemungkinan solusi meningkat secara eksponensial seiring bertambahnya jumlah kota. Untuk n kota, jumlah kemungkinan rute adalah (n − 1)! / 2. Misalnya, untuk 10 kota terdapat 181.440 kemungkinan rute, dan untuk 20 kota jumlahnya bisa mencapai triliunan.
Karena itu, pendekatan pencarian solusi secara brute force menjadi tidak efisien. Solusinya adalah menggunakan algoritma heuristik seperti Genetic Algorithm (GA), yang mampu menemukan solusi mendekati optimal dengan waktu yang jauh lebih singkat.

2. Mengapa Menggunakan Genetic Algorithm (GA)
Genetic Algorithm (GA) adalah metode optimasi berbasis populasi yang meniru proses evolusi biologis. GA bekerja dengan prinsip seleksi alam melalui beberapa tahapan:
	Membentuk populasi solusi awal secara acak.
	Mengevaluasi kualitas setiap solusi (fitness).
	Menggabungkan solusi yang baik melalui proses crossover.
	Melakukan mutasi untuk menjaga keberagaman populasi.
	Mempertahankan individu terbaik di setiap generasi.
Dengan iterasi berulang, populasi akan berevolusi menuju solusi yang lebih baik. Dalam konteks TSP, GA membantu menemukan urutan kunjungan kota dengan total jarak terpendek tanpa mencoba semua kombinasi secara eksplisit.

3. Penjelasan Setiap Bagian Kode
Bagian 1 — Definisi Data Kota
# --- 1. Data Kota dengan Nama ---
city_names = ["Jakarta", "Bandung", "Surabaya", "Yogyakarta", "Semarang", "Denpasar"]

# Koordinat (x, y) fiktif untuk tiap kota
# Misalnya mewakili posisi geografis dalam skala tertentu (bukan real)
city_coords = [
    (0, 0),     # Jakarta
    (2, 3),     # Bandung
    (6, 8),     # Surabaya
    (3, 5),     # Yogyakarta
    (4, 4),     # Semarang
    (8, 2)      # Denpasar
]

# Jadi indeks 0 = Jakarta, 1 = Bandung, dst.
# Dengan cara ini, kita bisa mencetak nama kota, bukan hanya angka.

Bagian ini mendefinisikan nama kota dan koordinat fiktif untuk setiap kota.
city_coords berisi posisi (x, y) di bidang dua dimensi. Nilai koordinat ini tidak merepresentasikan lokasi geografis sebenarnya, melainkan digunakan untuk menghitung jarak antar kota.
Bagian 2 — Fungsi Jarak Antar Kota
import numpy as np

def distance(city1, city2):
    return np.sqrt((city1[0] - city2[0])**2 + (city1[1] - city2[1])**2)

Fungsi ini menghitung jarak antar dua kota menggunakan rumus Euclidean:
d= √((x_2-x_1 )^2+(y_2-y_1 )^2 )
Hasilnya berupa jarak dalam satuan unit koordinat.
Bagian 3 — Inisialisasi Genetic Algorithm
import random
from deap import base, creator, tools, algorithms

# --- GA Setup ---
creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
creator.create("Individual", list, fitness=creator.FitnessMin)

toolbox = base.Toolbox()
toolbox.register("indices", random.sample, range(len(city_coords)), len(city_coords))
toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.indices)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

Penjelasan:
	creator.create("FitnessMin", ...): mendefinisikan bahwa kita ingin meminimalkan nilai fitness (total jarak).
	creator.Individual: setiap individu adalah daftar urutan kota, misalnya [0, 2, 1, 4, 3, 5].
	toolbox: wadah berisi fungsi-fungsi yang digunakan dalam GA.
	toolbox.register("indices", ...): membuat urutan kota acak untuk solusi awal.
	population: kumpulan individu yang akan dievolusikan.

Bagian 4 — Fungsi Evaluasi (Fitness Function)
def evaluate(individual):
    total_distance = 0
    for i in range(len(individual)):
        city1 = city_coords[individual[i]]
        city2 = city_coords[individual[(i + 1) % len(individual)]]  # kembali ke awal
        total_distance += distance(city1, city2)
    return (total_distance,)
Penjelasan:
	Fungsi ini menghitung total jarak tempuh dari satu rute penuh.
	individual berisi urutan indeks kota.
	(i + 1) % len(individual) memastikan bahwa kota terakhir terhubung kembali ke kota awal.
	Fungsi mengembalikan satu nilai fitness, yaitu total jarak (semakin kecil semakin baik).

Bagian 5 — Operator GA dan Parameter Evolusi
toolbox.register("evaluate", evaluate)
toolbox.register("mate", tools.cxOrdered)
toolbox.register("mutate", tools.mutShuffleIndexes, indpb=0.1)
toolbox.register("select", tools.selTournament, tournsize=3)

population_size = 100
num_generations = 200
crossover_prob = 0.9
mutation_prob = 0.1
Penjelasan:
	cxOrdered: operator crossover yang cocok untuk TSP karena mempertahankan urutan kota yang valid.
	mutShuffleIndexes: operator mutasi yang menukar posisi dua kota secara acak.
	selTournament: metode seleksi yang memilih individu terbaik berdasarkan turnamen kecil.
	Parameter:
	population_size: jumlah individu dalam satu generasi.
	num_generations: jumlah generasi evolusi.
	crossover_prob: peluang crossover.
	mutation_prob: peluang mutasi.

Bagian 6 — Proses Evolusi
def main():
    pop = toolbox.population(n=population_size)
    hof = tools.HallOfFame(1)

    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("avg", np.mean)
    stats.register("min", np.min)

    pop, logbook = algorithms.eaSimple(
        pop, toolbox,
        cxpb=crossover_prob,
        mutpb=mutation_prob,
        ngen=num_generations,
        stats=stats,
        halloffame=hof,
        verbose=True
    )
    return pop, logbook, hof

Penjelasan:
	pop: populasi awal.
	HallOfFame: menyimpan individu terbaik yang pernah ditemukan selama proses evolusi.
	stats: mengatur statistik yang ingin dicatat, seperti nilai rata-rata dan minimum fitness di setiap generasi.
	eaSimple: fungsi bawaan DEAP yang menjalankan seluruh proses evolusi GA.
	verbose=True: menampilkan log hasil setiap generasi di terminal.

Bagian 7 — Menampilkan Hasil Akhir
if __name__ == "__main__":
    pop, logbook, hof = main()

    best_route = hof[0]
    best_distance = evaluate(best_route)[0]

    print("=== Rute Terbaik Ditemukan ===")
    for i in best_route:
        print(f"{city_names[i]} -> ", end="")
    print(f"{city_names[best_route[0]]} (kembali ke awal)")

    print(f"\nTotal jarak tempuh: {best_distance:.2f}")
Penjelasan:
	hof[0]: individu terbaik hasil evolusi.
	Program mencetak urutan nama kota sesuai hasil GA.
	best_distance: total jarak dari rute terbaik.
	Nilai jarak ini dihitung berdasarkan koordinat fiktif dan belum memiliki satuan fisik (misalnya kilometer) kecuali ditetapkan secara eksplisit.

Aspek & Keterangan
Tujuan-->Menentukan urutan kunjungan kota dengan jarak total terpendek
Metode-->Genetic Algorithm (GA)
Representasisolusi-->Urutan indeks kota
Fungsi evaluasi-->Total jarak perjalanan
Hasil-->Urutan kota terbaik dan total jarak tempuh
