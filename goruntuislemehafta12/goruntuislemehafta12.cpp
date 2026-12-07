// Goruntu Isleme Odevi - Gorev 1..5  (C++ / OpenCV, Visual Studio)
// Tum dosyalar proje klasorunde olmali (Debug > Properties > Working Directory = $(ProjectDir)).
// Mutlaka Release x64 modunda derleyin (Gorev 3 yavas dongu icerir).

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>
#include <fstream>
#include <sstream>
#include <chrono>
#include <regex>
#include <algorithm>
#include <iomanip>

using namespace cv;
using namespace std;

const string FIKSTUR_A = "fikstur_A.png";
const string FIKSTUR_B = "fikstur_B.png";
const string SABLON_PARCA = "sablon_parca.png";
const string JSON_A = "fikstur_A_dogru_cevap.json";
const string JSON_B = "fikstur_B_dogru_cevap.json";
const string VID_KOLAY = "konveyor_kolay.mp4";
const string VID_ZOR = "konveyor_zor.mp4";
const string SABLON_KONV = "sablon_konveyor.png";
const string JSON_KOLAY = "konveyor_kolay_dogru_cevap.json";
const string JSON_ZOR = "konveyor_zor_dogru_cevap.json";

const int   LINE_X = 480;   // sayim cizgisi
const float THR_KOLAY = 0.80f; // Gorev 4 esikleri (Gorev 5 sonucuna gore ayarlayin)
const float THR_ZOR = 0.75f;
const float TRACK_DIST = 80.f;  // iki kare arasinda ayni parca sayilmak icin max mesafe (piksel)
const int   TRACK_MISSED = 8;     // parca kac kare kayip olabilir

// ================================== YARDIMCI FONKSIYONLAR ==================================
static Mat loadGray(const string& p) {
    Mat m = imread(p, IMREAD_GRAYSCALE);
    if (m.empty()) cerr << "HATA: dosya acilamadi -> " << p << endl;
    return m;
}
static Mat loadColor(const string& p) {
    Mat m = imread(p, IMREAD_COLOR);
    if (m.empty()) cerr << "HATA: dosya acilamadi -> " << p << endl;
    return m;
}
static void showFit(const string& win, const Mat& img, int maxW = 1500, int maxH = 850) {
    double s = min(1.0, min((double)maxW / img.cols, (double)maxH / img.rows));
    Mat v;
    if (s < 1.0) resize(img, v, Size(), s, s, INTER_AREA); else v = img;
    imshow(win, v);
}
// Skor haritasini renkli goruntuye cevirir. invert=true -> kucuk deger iyi (SQDIFF) ise ters cevir.
// Harita, goruntu boyutuna siyah dolgu ile tamamlanir (piksel konumu = sablonun sol ust kosesi).
static Mat scoreToVis(Mat r, Size full, bool invert) {
    patchNaNs(r, 0);
    Mat n; normalize(r, n, 0, 255, NORM_MINMAX); n.convertTo(n, CV_8U);
    if (invert) n = 255 - n;
    Mat c; applyColorMap(n, c, COLORMAP_JET);
    Mat pad = Mat::zeros(full, CV_8UC3);
    c.copyTo(pad(Rect(0, 0, c.cols, c.rows)));
    return pad;
}
static Mat makeGrid(const vector<Mat>& imgs, int cols, int cellW) {
    int cellH = cvRound(imgs[0].rows * (double)cellW / imgs[0].cols);
    int rows = ((int)imgs.size() + cols - 1) / cols;
    Mat canvas = Mat::zeros(rows * cellH, cols * cellW, CV_8UC3);
    for (size_t i = 0; i < imgs.size(); ++i) {
        Mat r; resize(imgs[i], r, Size(cellW, cellH), 0, 0, INTER_AREA);
        r.copyTo(canvas(Rect((int)(i % cols) * cellW, (int)(i / cols) * cellH, cellW, cellH)));
    }
    return canvas;
}
static string readText(const string& p) {
    ifstream f(p, ios::binary);
    stringstream ss; ss << f.rdbuf();
    return ss.str();
}
static void dumpJson(const string& label, const string& path) {
    string s = readText(path);
    cout << "\n--- " << label << " (" << path << ") ---\n";
    if (s.empty()) { cout << "(JSON okunamadi / bos)\n"; return; }
    cout << s.substr(0, 1500) << (s.size() > 1500 ? "\n...(kesildi)" : "") << endl;
}
// JSON icinde "count/say/toplam/total/adet" iceren bir anahtarin sayi degerini bulmaya calisir.
static int readTruthCount(const string& path) {
    string s = readText(path);
    regex re("\"[^\"]*(count|say|toplam|total|adet)[^\"]*\"\\s*:\\s*(\\d+)", regex::icase);
    smatch m;
    if (regex_search(s, m, re)) return stoi(m[2]);
    return -1;
}

// ============================ SABLON ESLEME + NMS ORTAK KODU ============================
struct Det { Rect box; float score; };

static Mat matchMap(const Mat& gray, const Mat& tpl) {
    Mat res;
    matchTemplate(gray, tpl, res, TM_CCOEFF_NORMED);
    patchNaNs(res, 0);
    return res;
}
// Esik + (yerel maksimum on filtresi) + cv::dnn::NMSBoxes
static vector<Det> extract(const Mat& res, const Mat& tpl, float thr, float nmsThr = 0.3f) {
    Mat dil;
    dilate(res, dil, getStructuringElement(MORPH_RECT, Size(5, 5)));
    vector<Rect> boxes; vector<float> scores;
    for (int y = 0; y < res.rows; ++y) {
        const float* p = res.ptr<float>(y);
        const float* d = dil.ptr<float>(y);
        for (int x = 0; x < res.cols; ++x)
            if (p[x] >= thr && p[x] == d[x]) {
                boxes.emplace_back(x, y, tpl.cols, tpl.rows);
                scores.push_back(p[x]);
            }
    }
    vector<int> idx;
    dnn::NMSBoxes(boxes, scores, thr, nmsThr, idx);
    vector<Det> out;
    for (int i : idx) out.push_back({ boxes[i], scores[i] });
    return out;
}
static vector<Det> findParts(const Mat& gray, const Mat& tpl, float thr) {
    return extract(matchMap(gray, tpl), tpl, thr);
}

// ====================================== GOREV 1 ======================================
static void gorev1() {
    Mat img = loadColor(FIKSTUR_A), tpl = loadColor(SABLON_PARCA);
    if (img.empty() || tpl.empty()) return;
    Mat g, t; cvtColor(img, g, COLOR_BGR2GRAY); cvtColor(tpl, t, COLOR_BGR2GRAY);

    struct M { int id; const char* name; } methods[] = {
        { TM_SQDIFF, "TM_SQDIFF" }, { TM_SQDIFF_NORMED, "TM_SQDIFF_NORMED" },
        { TM_CCORR, "TM_CCORR" }, { TM_CCORR_NORMED, "TM_CCORR_NORMED" },
        { TM_CCOEFF, "TM_CCOEFF" }, { TM_CCOEFF_NORMED, "TM_CCOEFF_NORMED" } };

    vector<Mat> maps, results;
    for (auto& m : methods) {
        Mat res; matchTemplate(g, t, res, m.id); patchNaNs(res, 0);
        double mn, mx; Point pmn, pmx; minMaxLoc(res, &mn, &mx, &pmn, &pmx);
        bool minBest = (m.id == TM_SQDIFF || m.id == TM_SQDIFF_NORMED);
        Point best = minBest ? pmn : pmx;
        cout << left << setw(18) << m.name << " en iyi konum = (" << best.x << "," << best.y
            << ")  min=" << mn << " max=" << mx << endl;

        Mat vis = scoreToVis(res, img.size(), minBest);   // sicak renk = iyi eslesme
        circle(vis, best + Point(t.cols / 2, t.rows / 2), 12, Scalar(255, 255, 255), 2);
        putText(vis, m.name, Point(10, 35), FONT_HERSHEY_SIMPLEX, 1.0, Scalar(255, 255, 255), 2);
        maps.push_back(vis);

        Mat r = img.clone();
        rectangle(r, Rect(best, t.size()), Scalar(0, 0, 255), 3);
        putText(r, m.name, Point(10, 35), FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 255, 255), 2);
        results.push_back(r);
    }
    Mat g1 = makeGrid(maps, 3, 600), g2 = makeGrid(results, 3, 600);
    imwrite("gorev1_skor_haritalari.png", g1);
    imwrite("gorev1_sonuclar.png", g2);
    showFit("Gorev1 - skor haritalari (sicak=iyi)", g1);
    showFit("Gorev1 - bulunan konumlar", g2);
    cout << "\nKaydedildi: gorev1_skor_haritalari.png, gorev1_sonuclar.png\n";
    waitKey(0); destroyAllWindows();
}

// ====================================== GOREV 2 ======================================
static vector<float> clusterCoords(vector<float> v, float tol) {
    sort(v.begin(), v.end());
    vector<float> out; if (v.empty()) return out;
    float sum = v[0], prev = v[0]; int n = 1;
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i] - prev > tol) { out.push_back(sum / n); sum = 0; n = 0; }
        sum += v[i]; n++; prev = v[i];
    }
    out.push_back(sum / n);
    return out;
}

// Cep izgarasi, 0.6 esigiyle bulunan parcalarin x/y merkezlerinin kumelenmesinden cikarilir.
// skor >= thrHigh : dogru | thrLow <= skor < thrHigh : ters/egik/kusurlu | bulunamayan cep : bos
static void analyzeFixture(const string& imgPath, const string& tag, const string& jsonPath,
    float thrLow = 0.6f, float thrHigh = 0.8f) {
    Mat img = loadColor(imgPath), tpl = loadGray(SABLON_PARCA);
    if (img.empty() || tpl.empty()) return;
    Mat g; cvtColor(img, g, COLOR_BGR2GRAY);

    vector<Det> dets = findParts(g, tpl, thrLow);
    vector<float> xs, ys;
    for (auto& d : dets) { xs.push_back(d.box.x + d.box.width / 2.f); ys.push_back(d.box.y + d.box.height / 2.f); }
    float tol = 0.5f * min(tpl.cols, tpl.rows);
    vector<float> cx = clusterCoords(xs, tol), cy = clusterCoords(ys, tol);

    int nDogru = 0, nTers = 0, nBos = 0;
    Mat out = img.clone();
    cout << "\n=== " << tag << " : " << cy.size() << " satir x " << cx.size() << " sutun cep ===\n";
    for (size_t r = 0; r < cy.size(); ++r) {
        for (size_t c = 0; c < cx.size(); ++c) {
            const Det* best = nullptr;
            for (auto& d : dets) {
                float dx = fabs(d.box.x + d.box.width / 2.f - cx[c]);
                float dy = fabs(d.box.y + d.box.height / 2.f - cy[r]);
                if (dx < tol && dy < tol && (!best || d.score > best->score)) best = &d;
            }
            string status; Scalar col; float sc = 0;
            if (!best) { status = "bos";               col = Scalar(0, 0, 255); nBos++; }
            else if (best->score >= thrHigh) { status = "dogru";            col = Scalar(0, 200, 0); nDogru++; sc = best->score; }
            else { status = "ters/egik/kusurlu"; col = Scalar(0, 165, 255); nTers++; sc = best->score; }
            Rect rc(cvRound(cx[c] - tpl.cols / 2.f), cvRound(cy[r] - tpl.rows / 2.f), tpl.cols, tpl.rows);
            rectangle(out, rc, col, 3);
            putText(out, status.substr(0, 5), rc.tl() + Point(3, 18), FONT_HERSHEY_SIMPLEX, 0.5, col, 2);
            cout << "Cep (" << r << "," << c << ") : " << setw(18) << left << status
                << " skor=" << fixed << setprecision(3) << sc << endl;
        }
    }
    cout << "OZET: dogru=" << nDogru << "  ters/egik/kusurlu=" << nTers << "  bos=" << nBos << endl;
    imwrite(tag + "_gorev2_sonuc.png", out);
    showFit("Gorev2 - " + tag, out, 1200, 800);
    dumpJson("Dogru cevap", jsonPath);
}

// fikstur_B uzerinde 0.6 ve 0.8 esiklerini karsilastir
static void compareThresholdsB() {
    Mat img = loadColor(FIKSTUR_B), tpl = loadGray(SABLON_PARCA);
    if (img.empty() || tpl.empty()) return;
    Mat g; cvtColor(img, g, COLOR_BGR2GRAY);
    Mat res = matchMap(g, tpl);
    vector<Mat> outs;
    for (float thr : { 0.6f, 0.8f }) {
        vector<Det> d = extract(res, tpl, thr);
        Mat o = img.clone();
        for (auto& x : d) {
            rectangle(o, x.box, Scalar(0, 255, 0), 2);
            putText(o, to_string(x.score).substr(0, 4), x.box.tl() + Point(2, 14), FONT_HERSHEY_SIMPLEX, 0.45, Scalar(0, 0, 255), 1);
        }
        putText(o, "esik=" + to_string(thr).substr(0, 3) + "  adet=" + to_string(d.size()), Point(10, 30),
            FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 0, 255), 2);
        cout << "fikstur_B  esik " << thr << " -> " << d.size() << " parca bulundu\n";
        imwrite("fikstur_B_esik_" + to_string(thr).substr(0, 3) + ".png", o);
        outs.push_back(o);
    }
    Mat grid = makeGrid(outs, 2, 700);
    showFit("Gorev2 - fikstur_B esik 0.6 | 0.8", grid);
}

static void gorev2() {
    analyzeFixture(FIKSTUR_A, "fikstur_A", JSON_A);
    analyzeFixture(FIKSTUR_B, "fikstur_B", JSON_B);
    compareThresholdsB();
    waitKey(0); destroyAllWindows();
}

// ====================================== GOREV 3 ======================================
// Sum of Squared Differences: R(x,y) = sum (I(x+i,y+j) - T(i,j))^2   (TM_SQDIFF ile ayni)
static Mat my_ssd(const Mat& img, const Mat& tpl) {
    CV_Assert(img.type() == CV_8U && tpl.type() == CV_8U);
    int rw = img.cols - tpl.cols + 1, rh = img.rows - tpl.rows + 1;
    Mat res(rh, rw, CV_32F);
    for (int y = 0; y < rh; ++y) {
        float* rp = res.ptr<float>(y);
        for (int x = 0; x < rw; ++x) {
            double s = 0;
            for (int ty = 0; ty < tpl.rows; ++ty) {
                const uchar* ip = img.ptr<uchar>(y + ty) + x;
                const uchar* tp = tpl.ptr<uchar>(ty);
                for (int tx = 0; tx < tpl.cols; ++tx) { int d = ip[tx] - tp[tx]; s += d * d; }
            }
            rp[x] = (float)s;
        }
    }
    return res;
}
// Sifir ortalamali normalize capraz korelasyon (TM_CCOEFF_NORMED ile ayni formul)
static Mat my_ncc(const Mat& img, const Mat& tpl) {
    CV_Assert(img.type() == CV_8U && tpl.type() == CV_8U);
    int rw = img.cols - tpl.cols + 1, rh = img.rows - tpl.rows + 1;
    Mat res(rh, rw, CV_32F);
    double N = (double)tpl.total();
    Mat tz; tpl.convertTo(tz, CV_32F, 1.0, -mean(tpl)[0]);   // T' = T - mean(T)
    double tn = norm(tz, NORM_L2SQR);                          // sum T'^2
    for (int y = 0; y < rh; ++y) {
        float* rp = res.ptr<float>(y);
        for (int x = 0; x < rw; ++x) {
            double sI = 0, sI2 = 0, sIT = 0;
            for (int ty = 0; ty < tpl.rows; ++ty) {
                const uchar* ip = img.ptr<uchar>(y + ty) + x;
                const float* tp = tz.ptr<float>(ty);
                for (int tx = 0; tx < tpl.cols; ++tx) { double v = ip[tx]; sI += v; sI2 += v * v; sIT += v * tp[tx]; }
            }
            double varI = sI2 - sI * sI / N;                   // sum (I - meanI)^2
            double den = sqrt(max(varI, 0.0) * tn);
            rp[x] = den > 1e-9 ? (float)(sIT / den) : 0.f;     // sum T' = 0 oldugu icin sIT yeterli
        }
    }
    return res;
}
static double msSince(chrono::steady_clock::time_point t0) {
    return chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();
}
static void compareWithCV(const string& name, const Mat& mine, const Mat& cvRes, double tMine, double tCv) {
    Mat d; absdiff(mine, cvRes, d);
    double mx; minMaxLoc(d, nullptr, &mx);
    double cvMax; minMaxLoc(cvRes, nullptr, &cvMax);
    cout << name << ":  ortalama |fark|=" << mean(d)[0] << "  maks |fark|=" << mx
        << "  (OpenCV maks deger=" << cvMax << ")\n"
        << "      sure: benim=" << tMine << " ms   OpenCV=" << tCv << " ms   (" << tMine / tCv << " kat yavas)\n";
}

static void gorev3() {
    Mat gA = loadGray(FIKSTUR_A), t = loadGray(SABLON_PARCA), gB = loadGray(FIKSTUR_B);
    if (gA.empty() || t.empty() || gB.empty()) return;

    cout << "\n--- fikstur_A uzerinde OpenCV ile karsilastirma ---\n";
    auto t0 = chrono::steady_clock::now();
    Mat ssd = my_ssd(gA, t); double tSsd = msSince(t0);
    t0 = chrono::steady_clock::now();
    Mat cvSsd; matchTemplate(gA, t, cvSsd, TM_SQDIFF); double tCvSsd = msSince(t0);
    compareWithCV("my_ssd vs TM_SQDIFF", ssd, cvSsd, tSsd, tCvSsd);

    t0 = chrono::steady_clock::now();
    Mat ncc = my_ncc(gA, t); double tNcc = msSince(t0);
    t0 = chrono::steady_clock::now();
    Mat cvNcc; matchTemplate(gA, t, cvNcc, TM_CCOEFF_NORMED); double tCvNcc = msSince(t0);
    compareWithCV("my_ncc vs TM_CCOEFF_NORMED", ncc, cvNcc, tNcc, tCvNcc);

    cout << "\n--- fikstur_B (egimli isik) ---\n";
    Mat ssdB = my_ssd(gB, t), nccB = my_ncc(gB, t);
    double mn, mx; Point pmn, pmx;
    minMaxLoc(ssdB, &mn, nullptr, &pmn, nullptr);
    minMaxLoc(nccB, nullptr, &mx, nullptr, &pmx);
    cout << "my_ssd en iyi konum (min) = (" << pmn.x << "," << pmn.y << ")  deger=" << mn << endl;
    cout << "my_ncc en iyi konum (max) = (" << pmx.x << "," << pmx.y << ")  skor=" << mx << endl;
    cout << "Hangisinin dogru parcayi buldugunu gorselden ve dogru cevap JSON'undan kontrol edin.\n";

    Mat imgB = loadColor(FIKSTUR_B);
    Mat o = imgB.clone();
    rectangle(o, Rect(pmn, t.size()), Scalar(0, 0, 255), 3);   // SSD : kirmizi
    rectangle(o, Rect(pmx, t.size()), Scalar(0, 255, 0), 3);   // NCC : yesil
    putText(o, "SSD=kirmizi  NCC=yesil", Point(10, 35), FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 255, 255), 2);
    Mat vs = scoreToVis(ssdB, imgB.size(), true), vn = scoreToVis(nccB, imgB.size(), false);
    putText(vs, "my_ssd (sicak=iyi)", Point(10, 35), FONT_HERSHEY_SIMPLEX, 1.0, Scalar(255, 255, 255), 2);
    putText(vn, "my_ncc (sicak=iyi)", Point(10, 35), FONT_HERSHEY_SIMPLEX, 1.0, Scalar(255, 255, 255), 2);
    Mat grid = makeGrid({ o, vs, vn }, 3, 600);
    imwrite("gorev3_fikstur_B.png", grid);
    showFit("Gorev3 - fikstur_B: SSD vs NCC", grid);
    waitKey(0); destroyAllWindows();
}

// ====================================== GOREV 4 ======================================
struct Track { Point2f last; int missed = 0; bool counted = false; };

struct LineCounter {
    vector<Track> tracks;
    int count = 0;
    void update(const vector<Det>& dets) {
        vector<Point2f> c;
        for (auto& d : dets) c.emplace_back(d.box.x + d.box.width / 2.f, d.box.y + d.box.height / 2.f);
        vector<bool> used(tracks.size(), false), detUsed(c.size(), false);
        for (size_t i = 0; i < c.size(); ++i) {
            int bi = -1; float bd = TRACK_DIST;
            for (size_t j = 0; j < tracks.size(); ++j) {
                if (used[j]) continue;
                float dd = (float)norm(c[i] - tracks[j].last);
                if (dd < bd) { bd = dd; bi = (int)j; }
            }
            if (bi >= 0) {
                used[bi] = true; detUsed[i] = true;
                Track& t = tracks[bi];
                if (!t.counted && t.last.x < LINE_X && c[i].x >= LINE_X) { t.counted = true; count++; } // soldan saga gecis
                t.last = c[i]; t.missed = 0;
            }
        }
        for (size_t j = 0; j < tracks.size(); ++j) if (!used[j]) tracks[j].missed++;
        tracks.erase(remove_if(tracks.begin(), tracks.end(), [](const Track& t) { return t.missed > TRACK_MISSED; }), tracks.end());
        for (size_t i = 0; i < c.size(); ++i)
            if (!detUsed[i]) { Track t; t.last = c[i]; t.counted = (c[i].x >= LINE_X); tracks.push_back(t); }
    }
};

static int countVideo(const string& vidPath, const string& outPath, float thr, const Mat& tpl) {
    VideoCapture cap(vidPath);
    if (!cap.isOpened()) { cerr << "Video acilamadi: " << vidPath << endl; return -1; }
    double fps = cap.get(CAP_PROP_FPS); if (fps <= 0) fps = 25;
    Size sz((int)cap.get(CAP_PROP_FRAME_WIDTH), (int)cap.get(CAP_PROP_FRAME_HEIGHT));
    VideoWriter writer(outPath, VideoWriter::fourcc('m', 'p', '4', 'v'), fps, sz);
    if (!writer.isOpened()) cerr << "Uyari: cikti videosu acilamadi: " << outPath << endl;

    LineCounter lc;
    Mat frame, g;
    while (cap.read(frame)) {
        cvtColor(frame, g, COLOR_BGR2GRAY);
        vector<Det> dets = findParts(g, tpl, thr);
        lc.update(dets);
        for (auto& d : dets) {
            rectangle(frame, d.box, Scalar(0, 255, 0), 2);
            circle(frame, Point(d.box.x + d.box.width / 2, d.box.y + d.box.height / 2), 3, Scalar(0, 0, 255), -1);
        }
        line(frame, Point(LINE_X, 0), Point(LINE_X, sz.height), Scalar(0, 0, 255), 2);
        putText(frame, "Sayac: " + to_string(lc.count), Point(20, 50), FONT_HERSHEY_SIMPLEX, 1.4, Scalar(0, 255, 255), 3);
        if (writer.isOpened()) writer.write(frame);
        imshow("Gorev4 - " + vidPath, frame);
        if (waitKey(1) == 27) break;   // ESC ile erken cik
    }
    destroyAllWindows();
    return lc.count;
}

static void gorev4() {
    Mat tpl = loadGray(SABLON_KONV);
    if (tpl.empty()) return;
    int k = countVideo(VID_KOLAY, "konveyor_kolay_cikti.mp4", THR_KOLAY, tpl);
    int z = countVideo(VID_ZOR, "konveyor_zor_cikti.mp4", THR_ZOR, tpl);
    cout << "\n=== GOREV 4 SONUC ===\n";
    cout << "Kolay video: bulunan = " << k << "   dogru = " << readTruthCount(JSON_KOLAY) << " (-1 => JSON'dan okunamadi)\n";
    cout << "Zor   video: bulunan = " << z << "   dogru = " << readTruthCount(JSON_ZOR) << " (-1 => JSON'dan okunamadi)\n";
    dumpJson("Kolay dogru cevap", JSON_KOLAY);
    dumpJson("Zor dogru cevap", JSON_ZOR);
}

// ====================================== GOREV 5 ======================================
static void gorev5() {
    Mat tpl = loadGray(SABLON_KONV);
    if (tpl.empty()) return;
    VideoCapture cap(VID_ZOR);
    if (!cap.isOpened()) { cerr << "Video acilamadi\n"; return; }

    vector<float> thrs;
    for (float t = 0.50f; t <= 0.901f; t += 0.05f) thrs.push_back(t);
    vector<LineCounter> counters(thrs.size());
    vector<long long> totalDets(thrs.size(), 0);

    Mat frame, g; int nFrames = 0;
    cout << "Zor video tek geciste tum esikler icin sayiliyor...\n";
    while (cap.read(frame)) {
        cvtColor(frame, g, COLOR_BGR2GRAY);
        Mat res = matchMap(g, tpl);                 // skor haritasi her kare icin bir kez
        for (size_t i = 0; i < thrs.size(); ++i) {
            vector<Det> d = extract(res, tpl, thrs[i]);
            totalDets[i] += (long long)d.size();
            counters[i].update(d);
        }
        nFrames++;
    }
    int truth = readTruthCount(JSON_ZOR);
    cout << "\nKare sayisi: " << nFrames << "   Dogru sayi (JSON): " << truth << " (-1 => okunamadi, elle girin)\n\n";
    cout << " Esik | Sayim | Toplam tespit | Durum\n";
    cout << "------+-------+---------------+---------------\n";
    ofstream csv("esik_tablosu.csv");
    csv << "esik,sayim,toplam_tespit\n";
    for (size_t i = 0; i < thrs.size(); ++i) {
        string durum = "-";
        if (truth >= 0) durum = counters[i].count < truth ? "EKSIK (parca kacti)" : counters[i].count > truth ? "FAZLA (pul/somun)" : "esit";
        cout << " " << fixed << setprecision(2) << thrs[i] << " | " << setw(5) << counters[i].count << " | "
            << setw(13) << totalDets[i] << " | " << durum << endl;
        csv << thrs[i] << "," << counters[i].count << "," << totalDets[i] << "\n";
    }
    cout << "\nTablo esik_tablosu.csv dosyasina da yazildi.\n";
    cout << "Yorum: sayim dogru sayinin altina dusmeye basladigi ilk esik = parcalarin kacmaya basladigi esik;\n"
        "dogru sayinin ustune ciktigi en dusuk esik = kare pul / somunlarin yanlislikla sayilmaya basladigi esik.\n";

    // ---- Fikstur sablonunu videoda dene ----
    cout << "\n--- Fikstur sablonu (" << SABLON_PARCA << ") videoda ---\n";
    Mat ft = loadGray(SABLON_PARCA);
    if (ft.empty()) return;
    cap.set(CAP_PROP_POS_FRAMES, 0);
    double bestOverall = -1; Mat bestFrame; Rect bestBox;
    long long det50 = 0, det70 = 0, det90 = 0; int n = 0;
    while (cap.read(frame)) {
        cvtColor(frame, g, COLOR_BGR2GRAY);
        if (ft.cols > g.cols || ft.rows > g.rows) { cout << "Sablon kareden buyuk!\n"; return; }
        Mat res = matchMap(g, ft);
        double mx; Point pm; minMaxLoc(res, nullptr, &mx, nullptr, &pm);
        if (mx > bestOverall) { bestOverall = mx; bestFrame = frame.clone(); bestBox = Rect(pm, ft.size()); }
        det50 += extract(res, ft, 0.5f).size();
        det70 += extract(res, ft, 0.7f).size();
        det90 += extract(res, ft, 0.9f).size();
        n++;
    }
    cout << "Tum karelerdeki en yuksek skor = " << bestOverall << endl;
    cout << "Toplam tespit  esik0.5=" << det50 << "  esik0.7=" << det70 << "  esik0.9=" << det90 << endl;
    if (!bestFrame.empty()) {
        rectangle(bestFrame, bestBox, Scalar(0, 0, 255), 3);
        putText(bestFrame, "en iyi skor: " + to_string(bestOverall).substr(0, 5), Point(20, 40), FONT_HERSHEY_SIMPLEX, 1.0, Scalar(0, 255, 255), 2);
        imwrite("gorev5_fikstur_sablon_videoda.png", bestFrame);
        showFit("Gorev5 - fikstur sablonu videoda (en iyi kare)", bestFrame);
        waitKey(0); destroyAllWindows();
    }
}

// ======================================== MAIN ========================================
int main() {
    while (true) {
        cout << "\n===== Goruntu Isleme Odevi =====\n"
            "1: Fikstürde tek parca (6 yontem)\n"
            "2: Fikstur doluluk kontrolu\n"
            "3: my_ssd / my_ncc\n"
            "4: Video parca sayimi\n"
            "5: Esik ve sablon analizi\n"
            "0: Cikis\nSecim: ";
        int s; if (!(cin >> s) || s == 0) break;
        switch (s) {
        case 1: gorev1(); break;
        case 2: gorev2(); break;
        case 3: gorev3(); break;
        case 4: gorev4(); break;
        case 5: gorev5(); break;
        default: cout << "Gecersiz secim\n";
        }
    }
    return 0;
}