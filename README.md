# LR Voice Clone v0.2 (prototipe, belum diuji build/jalan)
1. Upload isi folder ke GitHub (termasuk .github), buka tab Actions, unduh artifact.
2. Salin .vst3 ke C:\Program Files\Common Files\VST3
3. Di PC: cd engine && pip install -r requirements.txt && python engine.py
   (unduhan model pertama besar; jika ada "No module named X", pip install X)
4. Buka plugin, centang izin, upload referensi (suara bersih, durasi bebas).

Latensi sekitar 1 detik, tergantung CPU. Pakai headphone.
Satu engine hanya melayani satu plugin. Hanya gunakan suara dengan izin pemiliknya.
Lisensi: model MeanVC2 Apache-2.0, speaker encoder CC BY-SA 3.0.
