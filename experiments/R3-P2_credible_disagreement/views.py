"""Training-only feature fitting. Predictions are hard bits for all three views."""
import io
from hashlib import sha256
import numpy as np
from scipy.fft import dct
from scipy.io import wavfile
from scipy.signal import butter, sosfilt
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer
from sklearn.pipeline import make_pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.model_selection import train_test_split

SEED = 42
# Financial services/credit, work, travel and vehicle-related requests.
ROUTE = set("""
transfer improve_credit_score replacement_card_duration application_status balance
freeze_account transactions rewards_balance pay_bill spending_history credit_score new_card
apr report_lost_card bill_due damaged_card routing credit_limit pin_change account_blocked
international_fees report_fraud min_payment direct_deposit interest_rate credit_limit_change
bill_balance redeem_rewards expiration_date order_checks card_declined
pto_request payday rollover_401k pto_request_status pto_used w2 schedule_meeting next_holiday
meeting_schedule taxes pto_balance income
travel_alert flight_status distance timezone lost_luggage travel_suggestion uber carry_on
travel_notification plug_type exchange_rate book_hotel current_location international_visa
vaccines directions book_flight share_location car_rental traffic
insurance_change oil_change_how mpg oil_change_when insurance tire_pressure schedule_maintenance
gas_type tire_change last_maintenance gas jump_start
""".split())


def split(labels):
    return train_test_split(np.arange(len(labels)), test_size=.30, random_state=SEED,
                            stratify=labels)


def text_data(rows):
    return np.array([r['text'] for r in rows]), np.array([r['intent'] for r in rows])


def train_text(x, intent):
    id_mask = intent != 'oos'
    y = np.isin(intent, list(ROUTE)).astype(int)
    def local():
        return make_pipeline(HashingVectorizer(analyzer='char', ngram_range=(2,2),
                                               n_features=128), LinearSVC(C=1, random_state=42))
    def words():
        return TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, min_df=2)
    def full():
        return FeatureUnion([('word', words()), ('char', TfidfVectorizer(
            analyzer='char_wb', ngram_range=(3,5), min_df=2, sublinear_tf=True))])
    # Intent-level verifier exploits finer training supervision. Its routing decision
    # is the route of the highest scoring intent.
    l = local().fit(x[id_mask], y[id_mask])
    remote = make_pipeline(TfidfVectorizer(max_features=200, sublinear_tf=True), LinearSVC(C=3, random_state=42)).fit(x[id_mask], y[id_mask])
    v = make_pipeline(full(), LinearSVC(C=1, random_state=42, dual=True)).fit(
        x[id_mask], intent[id_mask])
    # Novelty detection: inner train-only validation learns a rejection boundary
    # from max score, margin and score dispersion of a multiclass ID model.
    tr, val = split(intent)
    tr = tr[id_mask[tr]]
    oos = []
    for vec in (local()[0], words(), full()):
        base = make_pipeline(vec, LinearSVC(C=1, random_state=42, dual=True)).fit(x[tr],intent[tr])
        reject = make_pipeline(StandardScaler(), SVC(kernel='linear', class_weight='balanced',
                                                     C=.3)).fit(novelty(base, x[val]), ~id_mask[val])
        oos.append((base, reject))
    return (l, remote, v), oos


def novelty(base, x):
    scores = np.sort(base.decision_function(x), axis=1)
    return np.c_[scores[:,-1], scores[:,-1]-scores[:,-2], scores.std(1)]


def predict_text(model, x, intent):
    (l, remote, v), oos = model
    mask = intent != 'oos'
    t = x[mask]
    y = np.isin(intent[mask], list(ROUTE))
    a = np.array([y, l.predict(t), remote.predict(t), np.isin(v.predict(t), list(ROUTE))], int)
    weak = a.copy()
    weak[1] = l.predict([s[:9] for s in t])
    b = np.array([~mask]+[reject.predict(novelty(base,x)) for base,reject in oos], int)
    return dict(balanced=a, masked=weak, oos=b)


def spectrum(x, sr, bands, top):
    frames = np.lib.stride_tricks.sliding_window_view(x, 200)[::80] * np.hanning(200)
    power = abs(np.fft.rfft(frames, 256))**2
    hz = np.fft.rfftfreq(256, 1/sr)
    edges = 700*np.expm1(np.linspace(0, np.log1p(top/700), bands+2))[:,None]
    ramps = (hz-edges[:-1])/np.diff(edges,axis=0)
    fb = np.maximum(0, np.minimum(ramps[:-1],1-ramps[1:]))
    return np.log(np.maximum(power @ fb.T, 1e-6))


def pool(m, parts):
    return np.concatenate([np.r_[z.mean(0),z.std(0)] for z in np.array_split(m,parts)])


def acoustic(blob, row):
    assert sha256(blob).hexdigest() == row['sha256']
    sr, x = wavfile.read(io.BytesIO(blob))
    assert sr == 8000 and x.ndim == 1
    x = x.astype(float)
    x /= max(1,abs(x).max())
    active = np.flatnonzero(abs(x)>.04)
    x = x[max(0,active[0]-160):active[-1]+160]
    x = np.pad(x,(0,max(0,800-len(x))))
    narrow = sosfilt(butter(6, 1000, fs=sr, output='sos'), x)
    low = spectrum(narrow, sr, 10, 1000)
    spec = spectrum(np.diff(x,prepend=0)+.03*x, sr, 32, 4000)
    spec -= spec.mean(1,keepdims=True)
    mfcc = dct(spec, norm='ortho')[:,1:16]
    return (pool(low,2), pool(spec,4),
            np.r_[pool(spec,5), pool(mfcc,3), pool(np.gradient(mfcc,axis=0),3),
                  pool(spec-spec.mean(0),4)])


def train_audio(features, digits, idx):
    return [make_pipeline(StandardScaler(), SVC(C=10, gamma='scale')).fit(f[idx], digits[idx])
            for f in features]


def predict_audio(models, features, digits, idx):
    return np.array([digits[idx]>=5]+[m.predict(f[idx])>=5 for m,f in zip(models,features)],int)
