### Pendahuluan

Sebelum masuk ke pembahasan utama, mari kita pahami dulu konteksnya.
Machine Learning adalah cabang dari kecerdasan buatan (Artificial Intelligence) yang memungkinkan komputer untuk belajar dari data tanpa harus diprogram secara langsung. Dengan kata lain, komputer dapat mengenali pola dan membuat keputusan berdasarkan data yang diberikan.
Dalam Machine Learning, terdapat beberapa pendekatan, seperti supervised learning, unsupervised learning, dan reinforcement learning.
Nah, SVM termasuk ke dalam supervised learning, artinya algoritma ini belajar dari data yang sudah memiliki label. Tujuannya adalah agar sistem dapat memprediksi label dari data baru yang belum diketahui.

### Pengertian Support Vector Machine

Support Vector Machine atau SVM adalah algoritma yang digunakan untuk memisahkan data menjadi dua atau lebih kelompok dengan menggunakan garis atau bidang batas terbaik yang disebut hyperplane.
Tujuan utama dari SVM adalah mencari hyperplane yang memiliki jarak atau margin terbesar terhadap titik-titik data dari masing-masing kelas.
Semakin besar jarak antar kelas (margin), semakin baik kemampuan model dalam memisahkan data dan mengenali pola baru.
Sebagai contoh, bayangkan kita punya dua kelompok data: titik biru dan titik merah.
Kalau kita gambar beberapa garis di antara dua kelompok itu, pasti ada banyak garis yang bisa memisahkan keduanya. Tapi SVM akan mencari satu garis terbaik — yaitu garis yang memiliki jarak paling lebar dari titik-titik terdekat kedua kelas.
Jarak inilah yang disebut margin, dan titik-titik yang paling dekat ke garis batas disebut support vectors, karena mereka yang “mendukung” atau menentukan posisi garis batas tersebut.

### Jenis - Jenis SVM

Secara umum, SVM dibedakan menjadi dua jenis, yaitu Linear SVM dan Non-Linear SVM.

1. **Linear SVM**
   Linear SVM digunakan ketika data dapat dipisahkan dengan garis lurus.
   Artinya, kalau kita menggambar di bidang dua dimensi, kita bisa menemukan garis yang memisahkan dua kelompok data tanpa ada tumpang tindih.
   Misalnya, kita ingin mengelompokkan siswa berdasarkan nilai ujian dan nilai tugas mereka. Jika data nilai tersebut bisa dipisahkan dengan garis lurus, 
   misalnya yang nilainya tinggi di satu sisi dan yang rendah di sisi lain, maka SVM akan mencari garis pemisah terbaik (hyperplane) di antara kedua
   kelompok itu.

   SVM tidak hanya mencari garis yang memisahkan, tapi juga memastikan jarak antar dua kelompok (margin) adalah yang paling besar. Dengan begitu, 
   prediksi untuk data baru menjadi lebih akurat dan stabil.

2. **Non-Linear SVM**
   Namun, dalam dunia nyata, data jarang sekali bisa dipisahkan secara lurus. Kadang titik-titik datanya tumpang tindih atau membentuk pola melingkar dan 
   acak.
   Untuk kasus seperti ini, SVM menggunakan teknik yang disebut Kernel Trick.
   Kernel Trick berfungsi untuk mengubah data dari ruang berdimensi rendah ke ruang berdimensi tinggi, sehingga data yang sebelumnya tidak bisa 
   dipisahkan dengan garis lurus, bisa dipisahkan di ruang baru tersebut.

Contohnya begini:
Bayangkan kamu punya dua kelompok data yang membentuk pola lingkaran — kelompok pertama di tengah, kelompok kedua mengelilinginya. Kalau kita hanya melihat dalam bidang dua dimensi, tidak mungkin memisahkan keduanya dengan satu garis lurus. Tapi, jika kita menaikkan datanya ke dimensi yang lebih tinggi (misalnya ke bentuk kerucut di ruang tiga dimensi), maka data tersebut bisa dipisahkan dengan bidang datar di tengahnya.
Nah, itulah prinsip kerja kernel pada SVM.
Beberapa jenis kernel yang umum digunakan:
 • Linear Kernel: digunakan jika data memang linear.
 • Polynomial Kernel: menggunakan fungsi polinomial untuk membuat batas yang melengkung.
 • RBF (Radial Basis Function) Kernel: paling populer karena fleksibel untuk berbagai bentuk data.
 • Sigmoid Kernel: menyerupai fungsi aktivasi pada jaringan saraf.

Jadi, SVM bisa dibilang sangat fleksibel — bisa menangani data sederhana maupun data yang kompleks hanya dengan mengganti jenis kernel yang sesuai.

### Cara Kerja SVM (Secara Umum)

Secara umum, cara kerja SVM bisa dijelaskan melalui beberapa tahapan sederhana:

Sebelum proses pelatihan dilakukan, biasanya data terlebih dahulu melalui tahap normalisasi atau scaling.
Tujuannya adalah agar setiap fitur memiliki skala nilai yang seimbang. Misalnya, jika satu fitur memiliki rentang nilai 0–1 dan fitur lain 0–1000, maka fitur dengan nilai besar akan mendominasi proses perhitungan. Dengan melakukan scaling, SVM dapat menilai setiap fitur secara proporsional dan menghasilkan batas pemisah (hyperplane) yang lebih akurat.

1. **Input Data Berlabel**
   SVM menerima data yang sudah memiliki label kelas. Misalnya, data pasien dengan label “sehat” dan “sakit”.

2. **Mencari Hyperplane Terbaik**
   Algoritma kemudian mencari hyperplane (garis atau bidang pemisah) yang bisa memisahkan dua kelas tersebut dengan margin terlebar.
   Selain menentukan hyperplane terbaik, dalam penerapan SVM ada dua parameter penting yang sangat mempengaruhi hasil klasifikasi, yaitu parameter C dan
   parameter gamma.

   Nilai C berfungsi untuk mengontrol seberapa ketat model memisahkan data. Jika nilai C besar, SVM akan berusaha memisahkan semua data dengan sangat   
   akurat, namun risikonya model bisa terlalu kaku dan mudah overfitting. Sebaliknya, jika nilai C kecil, model akan memberi toleransi pada beberapa data 
   yang salah klasifikasi agar margin pemisahnya lebih lebar dan general.

   Sementara itu, gamma berperan dalam menentukan seberapa besar pengaruh satu titik data terhadap area di sekitarnya. Nilai gamma yang besar akan 
   membuat batas pemisah menjadi lebih sensitif terhadap data, sedangkan gamma kecil menghasilkan batas yang lebih halus dan stabil.

3. **Menentukan Support Vectors**
   Data yang paling dekat dengan hyperplane disebut support vectors, dan mereka inilah yang menentukan posisi garis batas.

4. **Prediksi Data Baru**
   Ketika ada data baru masuk, SVM melihat di sisi mana data tersebut berada terhadap hyperplane, lalu menentukan kelasnya sesuai posisi itu.

   Jadi secara singkat, SVM belajar dari data lama untuk menentukan garis batas terbaik, lalu menggunakan garis itu untuk mengklasifikasikan data baru.

### Contoh Penerapan SVM — Klasifikasi Email Spam dan Non-Spam

Setiap hari, kita menerima banyak email — sebagian penting, sebagian lagi hanya spam seperti iklan, promosi, atau pesan penipuan.
Sistem email modern seperti Gmail dan Outlook menggunakan algoritma Machine Learning, salah satunya Support Vector Machine (SVM), untuk membedakan mana pesan yang layak masuk ke kotak masuk dan mana yang harus disaring sebagai spam.

1. **Kumpulkan Data**
   Pertama, sistem membutuhkan data email yang sudah berlabel, artinya sudah diketahui mana yang spam dan mana yang bukan spam.
   Contohnya:
   
<img width="360" height="184" alt="image" src="https://github.com/user-attachments/assets/316d14ff-48ef-4370-bf4a-74cd0710bbc3" />

2. **Ekstraksi Fitur dari Isi Email**
   Email bukan angka, jadi SVM tidak bisa langsung memproses teks.
   Karena itu, isi email diubah menjadi fitur numerik, contohnya:
    • Frekuensi kata seperti: “gratis”, “promo”, “diskon”, “klik”, “rekening”.
    • Jumlah link di dalam email.

   Misalnya:
   
<img width="304" height="182" alt="image" src="https://github.com/user-attachments/assets/523073a2-0954-4d06-9aa3-da3e64153bb2" />

  Data seperti ini kemudian diubah menjadi vektor angka, misalnya:
   - Email 1 → [3, 2, 1] (Spam)
   - Email 2 → [0, 0, 0] (Bukan Spam)
  Sebelum proses pelatihan dilakukan, data email biasanya dinormalisasi terlebih dahulu agar setiap fitur — seperti frekuensi kata, jumlah link, dan 
  panjang subjek memiliki skala yang seimbang. Hal ini penting karena fitur dengan nilai besar bisa saja mendominasi hasil perhitungan SVM.

3. **Pelatihan Model (Training)**
   SVM kemudian mempelajari pola dari email-email tersebut.
   Tujuannya adalah menemukan hyperplane terbaik yang memisahkan dua kelompok:
    • Di satu sisi: email spam.
    • Di sisi lain: email yang bukan spam.

  Bayangkan kita punya ribuan titik data, di mana tiap titik mewakili satu email.
  SVM akan menarik “garis pemisah” di tengah-tengah dua kelompok titik itu dengan jarak (margin) yang paling besar.
  Kalau kita ibaratkan, email spam itu seperti titik-titik di sisi kanan karena punya banyak kata promosi dan tautan, sedangkan email biasa berada di 
  sisi kiri karena bahasanya normal dan jarang mengandung link. Nah, SVM berusaha menarik garis tengah di antara keduanya agar bisa membedakan dua 
  kelompok ini secara otomatis.

  
<img width="472" height="315" alt="image" src="https://github.com/user-attachments/assets/e1623ddc-7a22-4527-92ee-ad612596dd4b" />

4. **Menentukan Support Vector**
   Beberapa email berada paling dekat dengan garis batas tadi — itulah yang disebut support vector.
   Support vector ini penting karena menentukan posisi dan arah hyperplane.
   Kalau ada data baru, SVM hanya perlu melihat jaraknya terhadap support vector untuk menentukan posisinya.
   Selain itu, dalam kasus klasifikasi email, parameter C dan gamma juga berpengaruh besar terhadap hasil model. Nilai C yang terlalu besar bisa membuat 
   model sangat ketat dan kurang fleksibel, sehingga ada kemungkinan salah mengenali email biasa sebagai spam. Sebaliknya, jika C terlalu kecil, model 
   bisa terlalu longgar dan melewatkan banyak spam.

5. **Prediksi Email Baru**
   Setelah model jadi, setiap email baru yang masuk akan diuji:
    • Jika posisinya berada di sisi “spam” → langsung dikirim ke folder spam.
    • Jika posisinya di sisi “non-spam” → masuk ke inbox pengguna.

   Jadi, sistem belajar dari contoh lama dan mampu menilai email baru secara otomatis tanpa campur tangan manusia.

### Kelebihan dan Kekurangan SVM

Seperti algoritma lain, SVM juga memiliki kelebihan dan kekurangan.

Kelebihan SVM antara lain:
Pertama, SVM memiliki akurasi yang tinggi untuk data yang kompleks namun berukuran kecil.
Kedua, SVM bekerja sangat baik pada data berdimensi tinggi karena fokus pada titik-titik data terdekat (support vectors), bukan keseluruhan dataset.
Ketiga, SVM cenderung tidak mudah mengalami overfitting jika parameter dan kernel dipilih dengan tepat.
Selain itu, SVM juga efektif dalam kasus klasifikasi yang memiliki batas yang jelas antar kelas.

Sedangkan kekurangan SVM adalah sebagai berikut:
Pertama, SVM kurang efisien jika digunakan pada dataset yang sangat besar, karena proses pelatihannya memerlukan waktu dan memori yang tinggi.
Kedua, jika data mengandung banyak noise atau tumpang tindih antar kelas, performa SVM bisa menurun.
Ketiga, pemilihan kernel dan parameter yang salah dapat membuat hasil klasifikasi menjadi buruk.
Dan terakhir, hasil model SVM sulit diinterpretasikan secara langsung karena modelnya berbasis pada vektor dan ruang dimensi.

