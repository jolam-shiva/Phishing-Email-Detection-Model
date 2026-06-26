"""
Phishing Email Detection Model
================================
Uses Scikit-learn to classify emails as Phishing or Safe
based on textual content, URL patterns, and engineered features.
"""

import re
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    roc_auc_score, roc_curve
)
from sklearn.base import BaseEstimator, TransformerMixin
from scipy.sparse import hstack, csr_matrix

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1.  SYNTHETIC DATASET
# ─────────────────────────────────────────────

PHISHING_EMAILS = [
    "URGENT: Your account has been suspended! Click here immediately: http://paypal-secure-login.suspicious-domain.com/verify to restore access. Provide your password now.",
    "Congratulations! You've won $1,000,000! Claim your prize at: http://prize-winner.free-money.xyz/claim Enter your bank account details to receive funds.",
    "Dear Customer, we detected unusual activity on your account. Verify immediately at http://bank-secure.phishing-site.ru/login or your account will be closed.",
    "Your Apple ID has been locked. Click http://apple-id-verify.scamsite.net/unlock and enter your credentials to unlock. Failure to comply = permanent suspension.",
    "IRS TAX REFUND ALERT: You are owed $3,240. Click http://irs-refund-now.suspicious.com to claim. Provide SSN and bank routing number.",
    "Netflix billing problem! Your subscription will be cancelled. Update payment at http://netflix-billing-update.phish.tk/pay immediately!",
    "PayPal: We noticed suspicious login. Confirm identity at http://paypal-confirm-id.hacker.pw/secure or we'll limit your account access permanently.",
    "FEDEX: Your package is held. Pay customs fee at http://fedex-customs-fee.malicious.org/pay $2.99 fee required within 24 hours.",
    "Amazon Security: Unusual sign-in detected. Click http://amazon-security-check.evil.com/verify to secure your account now!!!",
    "Your email storage is 99% full! Upgrade FREE at http://emailstorage-upgrade.spam-domain.biz/free Click now or lose all emails!",
    "WINNER NOTIFICATION: Your email won our lottery! Claim $500,000 prize at http://lottery-winner.scam.net. Send personal details to claim.",
    "Urgent: Password expires in 1 hour! Reset at http://corp-password-reset.suspicious.info/reset before losing all access to your account.",
    "Bank Alert: Card ending 4321 flagged for fraud. Verify at http://bank-fraud-alert.fake-bank.com/verify immediately to avoid charges.",
    "Microsoft Account: Hacking attempt detected! Secure your account http://microsoft-security.phish-domain.net/protect Enter credentials to verify identity.",
    "CRYPTO GIVEAWAY: Elon Musk sending 1 BTC to first 1000 users! Register at http://crypto-giveaway.scam-crypto.com now! Limited time only!",
    "Your Dropbox files will be deleted! Re-authenticate at http://dropbox-reauth.malware-site.org/login within 48 hours to keep files.",
    "HR Department: Urgent payroll issue. Login to verify salary at http://hr-payroll-verify.company-spoof.com/salary Deadline today.",
    "Gmail Security: Account breach detected! Change password http://gmail-security-breach.hacker.xyz/change or account will be suspended.",
    "UPS Delivery Failed: Reschedule at http://ups-delivery.scam-shipping.net/reschedule $1.50 redelivery fee required. Pay now!",
    "COVID Relief Fund: You qualify for $3,200 stimulus. Apply at http://covid-relief-fund.scam.biz/apply Submit SSN and bank details.",
    "Your subscription auto-renews for $299! Cancel at http://subscription-cancel.fake-billing.com/cancel immediately if not authorized.",
    "LinkedIn: Someone viewed your profile 500 times! See who at http://linkedin-profile-views.phish.ml/reveal Enter credentials to view.",
    "Urgent wire transfer required! CEO needs $50,000 sent to http://wire-transfer.fraudulent-bank.net/transfer Confidential - act immediately.",
    "Your phone number will be deactivated! Verify at http://phone-verify.telecom-scam.com/verify within 24 hours. Enter OTP and personal details.",
    "Social Security frozen! Call 1-800-FAKE or visit http://ssa-account-frozen.scam.org/verify Provide SSN immediately to unfreeze.",
]

SAFE_EMAILS = [
    "Hi John, just wanted to follow up on the project proposal we discussed last Tuesday. Let me know if you have any questions about the timeline.",
    "Monthly newsletter: New features released this quarter include improved search functionality and updated dashboard analytics. Read more on our blog.",
    "Your order #12345 has been shipped! Expected delivery: Thursday, June 26. Track your package on our website using your order number.",
    "Meeting reminder: Team standup tomorrow at 9:00 AM in Conference Room B. Agenda attached. Please review before the meeting.",
    "Hi Sarah, thank you for attending our webinar on data privacy. Here's a summary of key points and the recording link.",
    "Your monthly statement for May is now available. Log into your account to view it. No action is required unless you see discrepancies.",
    "New article published: 'Best Practices for Remote Work in 2024.' We think you'll find the productivity tips especially useful.",
    "Hi team, just a reminder that the office will be closed on Monday for the holiday. Enjoy the long weekend!",
    "Your appointment is confirmed for June 28th at 2:00 PM. Please arrive 10 minutes early. Reply to this email to reschedule if needed.",
    "Quarterly performance review scheduled for next week. Please complete the self-assessment form by end of day Friday.",
    "Thanks for your purchase! Your receipt for $45.99 is attached. Contact support if you have any issues with your order.",
    "Welcome to the team, Alex! Your onboarding materials are attached. Your first day is July 1st — we're excited to have you!",
    "Hi there, we've updated our privacy policy. The main changes relate to how we handle data storage. Full details at our website.",
    "Your flight booking confirmation: NYC to London, July 15th. Booking reference: AB1234. Check-in opens 24 hours before departure.",
    "Python tip of the week: Use list comprehensions to write more concise code. Example: [x**2 for x in range(10)]",
    "Good news — your support ticket #5678 has been resolved. Let us know if the issue persists and we'll be happy to help.",
    "Reminder: Your library books are due back on June 30th. Renew online through your library account if you need more time.",
    "The weekly team digest is ready: sprint velocity up 15%, two tickets closed, code review backlog cleared. Great work everyone!",
    "Hi Dr. Smith, your conference abstract has been accepted for presentation at the annual symposium in September. Congratulations!",
    "Your gym membership renews on July 1st for $29.99/month. Manage your subscription in your account settings anytime.",
    "New comment on your GitHub pull request: 'Looks great! Small nit — could we add a unit test for the edge case on line 42?'",
    "The research paper you requested is now available for download in your library account. Enjoy your reading!",
    "Hi everyone, the community garden cleanup is scheduled for this Saturday at 10 AM. Bring gloves and we'll provide tools.",
    "Your tax documents for 2024 are ready to download from your account portal. Please review and file before the April deadline.",
    "Friendly reminder: the charity 5K run is in two weeks. Don't forget to pick up your race bib from the community center.",
]

def build_dataset():
    emails = PHISHING_EMAILS + SAFE_EMAILS
    labels = [1] * len(PHISHING_EMAILS) + [0] * len(SAFE_EMAILS)
    df = pd.DataFrame({"email": emails, "label": labels})
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df

# ─────────────────────────────────────────────
# 2.  FEATURE ENGINEERING
# ─────────────────────────────────────────────

class EmailFeatureExtractor(BaseEstimator, TransformerMixin):
    """Extracts handcrafted numeric features from raw email text."""

    PHISHING_KEYWORDS = [
        'urgent', 'immediately', 'verify', 'suspend', 'account', 'click here',
        'confirm', 'password', 'login', 'update', 'limited time', 'winner',
        'congratulations', 'prize', 'free', 'claim', 'bank', 'credit card',
        'ssn', 'social security', 'unusual activity', 'locked', 'breach',
        'act now', 'expire', 'cancel', 'billing', 'refund', 'reward',
        'blocked', 'access denied', 'security alert', 'hacked', 'compromised'
    ]

    URL_PATTERN = re.compile(r'http[s]?://\S+')
    IP_URL_PATTERN = re.compile(r'http[s]?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}')
    SUSPICIOUS_TLDS = {'.xyz', '.tk', '.pw', '.ru', '.biz', '.info', '.net',
                       '.ml', '.gq', '.cf', '.ga', '.online', '.site', '.click'}
    EXCLAIM_PATTERN = re.compile(r'!')
    CAPS_PATTERN = re.compile(r'\b[A-Z]{3,}\b')

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.array([self._extract(email) for email in X])

    def _extract(self, text: str) -> list:
        text_lower = text.lower()
        urls = self.URL_PATTERN.findall(text)

        # URL-based features
        num_urls = len(urls)
        has_ip_url = int(bool(self.IP_URL_PATTERN.search(text)))
        has_suspicious_tld = int(any(
            any(tld in url.lower() for tld in self.SUSPICIOUS_TLDS)
            for url in urls
        ))
        avg_url_length = np.mean([len(u) for u in urls]) if urls else 0
        url_has_subdomain_count = sum(
            1 for u in urls if u.count('.') > 2
        )

        # Keyword features
        keyword_count = sum(1 for kw in self.PHISHING_KEYWORDS if kw in text_lower)
        keyword_density = keyword_count / max(len(text.split()), 1)

        # Structural features
        exclamation_count = len(self.EXCLAIM_PATTERN.findall(text))
        caps_word_count = len(self.CAPS_PATTERN.findall(text))
        text_length = len(text)
        avg_word_length = np.mean([len(w) for w in text.split()]) if text.split() else 0

        # Urgency/scare indicators
        has_dollar_sign = int('$' in text)
        has_percentage = int('%' in text)
        has_phone_number = int(bool(re.search(r'\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b', text)))
        urgency_phrases = ['24 hours', '48 hours', 'immediately', 'right now',
                           'act now', 'deadline', 'expires', 'suspended']
        urgency_score = sum(1 for p in urgency_phrases if p in text_lower)

        return [
            num_urls, has_ip_url, has_suspicious_tld, avg_url_length,
            url_has_subdomain_count, keyword_count, keyword_density,
            exclamation_count, caps_word_count, text_length,
            avg_word_length, has_dollar_sign, has_percentage,
            has_phone_number, urgency_score
        ]

    @property
    def feature_names(self):
        return [
            'num_urls', 'has_ip_url', 'has_suspicious_tld', 'avg_url_length',
            'url_subdomain_count', 'keyword_count', 'keyword_density',
            'exclamation_count', 'caps_word_count', 'text_length',
            'avg_word_length', 'has_dollar_sign', 'has_percentage',
            'has_phone_number', 'urgency_score'
        ]

# ─────────────────────────────────────────────
# 3.  COMBINED PIPELINE
# ─────────────────────────────────────────────

class PhishingDetector:
    def __init__(self):
        self.tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=3000,
            sublinear_tf=True,
            stop_words='english'
        )
        self.feature_extractor = EmailFeatureExtractor()
        self.scaler = StandardScaler()
        self.model = GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=4,
            random_state=42
        )
        self._fitted = False

    def _build_features(self, X, fit=False):
        if fit:
            tfidf_feats = self.tfidf.fit_transform(X)
            hand_feats = self.feature_extractor.fit_transform(X)
            hand_feats_scaled = self.scaler.fit_transform(hand_feats)
        else:
            tfidf_feats = self.tfidf.transform(X)
            hand_feats = self.feature_extractor.transform(X)
            hand_feats_scaled = self.scaler.transform(hand_feats)

        return hstack([tfidf_feats, csr_matrix(hand_feats_scaled)])

    def fit(self, X_train, y_train):
        features = self._build_features(X_train, fit=True)
        self.model.fit(features, y_train)
        self._fitted = True
        return self

    def predict(self, X):
        features = self._build_features(X)
        return self.model.predict(features)

    def predict_proba(self, X):
        features = self._build_features(X)
        return self.model.predict_proba(features)

    def score(self, X, y):
        return accuracy_score(y, self.predict(X))

# ─────────────────────────────────────────────
# 4.  TRAINING & EVALUATION
# ─────────────────────────────────────────────

def train_and_evaluate():
    print("\n" + "="*60)
    print("   PHISHING EMAIL DETECTION MODEL")
    print("="*60)

    df = build_dataset()
    print(f"\n📊 Dataset: {len(df)} emails ({df['label'].sum()} phishing, {(df['label']==0).sum()} safe)")

    X_train, X_test, y_train, y_test = train_test_split(
        df['email'], df['label'], test_size=0.25, random_state=42, stratify=df['label']
    )
    print(f"   Train: {len(X_train)} | Test: {len(X_test)}")

    detector = PhishingDetector()
    print("\n🔧 Training model...")
    detector.fit(X_train.tolist(), y_train.tolist())

    y_pred = detector.predict(X_test.tolist())
    y_proba = detector.predict_proba(X_test.tolist())[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    roc_auc  = roc_auc_score(y_test, y_proba)
    cm       = confusion_matrix(y_test, y_pred)

    print(f"\n✅ Accuracy : {accuracy*100:.1f}%")
    print(f"   ROC-AUC  : {roc_auc:.4f}")
    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Safe", "Phishing"]))

    return detector, X_test, y_test, y_pred, y_proba, cm, accuracy, roc_auc, df

# ─────────────────────────────────────────────
# 5.  VISUALIZATION
# ─────────────────────────────────────────────

def plot_results(cm, accuracy, roc_auc, y_test, y_proba, df):
    fig = plt.figure(figsize=(18, 12))
    fig.patch.set_facecolor('#0d1117')

    DARK   = '#0d1117'
    CARD   = '#161b22'
    BORDER = '#30363d'
    GREEN  = '#3fb950'
    RED    = '#f85149'
    BLUE   = '#58a6ff'
    ORANGE = '#e3b341'
    TEXT   = '#e6edf3'
    MUTED  = '#8b949e'

    plt.rcParams.update({
        'text.color': TEXT, 'axes.labelcolor': TEXT,
        'xtick.color': MUTED, 'ytick.color': MUTED,
        'axes.edgecolor': BORDER,
    })

    # ── Title bar ──────────────────────────────
    fig.text(0.5, 0.97, '🛡  Phishing Email Detection Model',
             ha='center', va='top', fontsize=20, fontweight='bold',
             color=TEXT, fontfamily='monospace')
    fig.text(0.5, 0.935, f'Accuracy: {accuracy*100:.1f}%   |   ROC-AUC: {roc_auc:.4f}',
             ha='center', va='top', fontsize=13, color=GREEN)

    gs = fig.add_gridspec(2, 3, hspace=0.45, wspace=0.38,
                          left=0.06, right=0.97, top=0.90, bottom=0.07)

    # ── 1. Confusion Matrix ────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor(CARD)
    norm_cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    colors = [[CARD, RED], [GREEN, CARD]]
    for i in range(2):
        for j in range(2):
            val = cm[i, j]
            pct = norm_cm[i, j] * 100
            bg  = GREEN if i == j else RED
            ax1.add_patch(plt.Rectangle((j-.5, i-.5), 1, 1,
                           facecolor=bg, alpha=0.25, zorder=1))
            ax1.text(j, i, f'{val}\n({pct:.0f}%)', ha='center', va='center',
                     fontsize=14, fontweight='bold', color=TEXT, zorder=2)
    ax1.set_xlim(-.5, 1.5); ax1.set_ylim(-.5, 1.5)
    ax1.set_xticks([0,1]); ax1.set_yticks([0,1])
    ax1.set_xticklabels(['Predicted Safe', 'Predicted Phishing'], fontsize=9)
    ax1.set_yticklabels(['Actual Safe', 'Actual Phishing'], fontsize=9)
    ax1.set_title('Confusion Matrix', color=TEXT, fontsize=12, pad=10)
    ax1.tick_params(length=0)
    for spine in ax1.spines.values(): spine.set_color(BORDER)

    # ── 2. ROC Curve ───────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(CARD)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    ax2.plot(fpr, tpr, color=BLUE, lw=2, label=f'AUC = {roc_auc:.3f}')
    ax2.fill_between(fpr, tpr, alpha=0.12, color=BLUE)
    ax2.plot([0,1],[0,1], '--', color=MUTED, lw=1)
    ax2.set_xlabel('False Positive Rate', fontsize=9)
    ax2.set_ylabel('True Positive Rate', fontsize=9)
    ax2.set_title('ROC Curve', color=TEXT, fontsize=12, pad=10)
    ax2.legend(fontsize=9, framealpha=0, labelcolor=BLUE)
    ax2.set_facecolor(CARD)
    for spine in ax2.spines.values(): spine.set_color(BORDER)
    ax2.grid(True, color=BORDER, alpha=0.5)

    # ── 3. Prediction probability distribution ─
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor(CARD)
    safe_probs  = y_proba[y_test == 0]
    phish_probs = y_proba[y_test == 1]
    bins = np.linspace(0, 1, 20)
    ax3.hist(safe_probs,  bins=bins, color=GREEN, alpha=0.7, label='Safe',     edgecolor=DARK)
    ax3.hist(phish_probs, bins=bins, color=RED,   alpha=0.7, label='Phishing', edgecolor=DARK)
    ax3.axvline(0.5, color=ORANGE, lw=1.5, linestyle='--', label='Threshold')
    ax3.set_xlabel('Phishing Probability', fontsize=9)
    ax3.set_ylabel('Count', fontsize=9)
    ax3.set_title('Prediction Confidence', color=TEXT, fontsize=12, pad=10)
    ax3.legend(fontsize=9, framealpha=0)
    for spine in ax3.spines.values(): spine.set_color(BORDER)
    ax3.grid(True, color=BORDER, alpha=0.5, axis='y')

    # ── 4. Top phishing keywords ───────────────
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor(CARD)
    extractor = EmailFeatureExtractor()
    kw_counts = {}
    phish_emails = df[df['label']==1]['email']
    for email in phish_emails:
        for kw in extractor.PHISHING_KEYWORDS:
            if kw in email.lower():
                kw_counts[kw] = kw_counts.get(kw, 0) + 1
    top_kw = sorted(kw_counts.items(), key=lambda x: x[1], reverse=True)[:10]
    kws, cnts = zip(*top_kw)
    bars = ax4.barh(list(reversed(kws)), list(reversed(cnts)),
                    color=RED, alpha=0.8, edgecolor=DARK, height=0.6)
    for bar, cnt in zip(bars, reversed(cnts)):
        ax4.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                 str(cnt), va='center', color=MUTED, fontsize=8)
    ax4.set_xlabel('Frequency in Phishing Emails', fontsize=9)
    ax4.set_title('Top Phishing Keywords', color=TEXT, fontsize=12, pad=10)
    ax4.set_facecolor(CARD)
    for spine in ax4.spines.values(): spine.set_color(BORDER)
    ax4.grid(True, color=BORDER, alpha=0.4, axis='x')
    ax4.tick_params(axis='y', labelsize=8)

    # ── 5. Engineered features comparison ─────
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_facecolor(CARD)
    feat_names = ['num_urls','keyword_count','exclamation_count',
                  'caps_word_count','urgency_score','has_suspicious_tld']
    feat_labels = ['# URLs','Keywords','Exclamations','CAPS Words','Urgency','Suspicious TLD']
    feats = extractor.transform(df['email'].tolist())
    feat_df = pd.DataFrame(feats, columns=extractor.feature_names)
    feat_df['label'] = df['label'].values
    phish_means = feat_df[feat_df['label']==1][feat_names].mean()
    safe_means  = feat_df[feat_df['label']==0][feat_names].mean()

    x = np.arange(len(feat_labels))
    w = 0.35
    ax5.bar(x - w/2, safe_means.values,  w, label='Safe',     color=GREEN, alpha=0.8, edgecolor=DARK)
    ax5.bar(x + w/2, phish_means.values, w, label='Phishing', color=RED,   alpha=0.8, edgecolor=DARK)
    ax5.set_xticks(x)
    ax5.set_xticklabels(feat_labels, rotation=30, ha='right', fontsize=8)
    ax5.set_ylabel('Mean Value', fontsize=9)
    ax5.set_title('Feature Comparison', color=TEXT, fontsize=12, pad=10)
    ax5.legend(fontsize=9, framealpha=0)
    for spine in ax5.spines.values(): spine.set_color(BORDER)
    ax5.grid(True, color=BORDER, alpha=0.4, axis='y')

    # ── 6. Model metrics summary ───────────────
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor(CARD)
    ax6.axis('off')
    from sklearn.metrics import precision_score, recall_score, f1_score
    metrics = {
        'Accuracy':  f'{accuracy*100:.1f}%',
        'ROC-AUC':   f'{roc_auc:.4f}',
        'Precision': f'{precision_score(y_test, (y_proba>=0.5).astype(int))*100:.1f}%',
        'Recall':    f'{recall_score(y_test, (y_proba>=0.5).astype(int))*100:.1f}%',
        'F1-Score':  f'{f1_score(y_test, (y_proba>=0.5).astype(int))*100:.1f}%',
        'Train Size': str(len(df) * 3 // 4),
        'Test Size':  str(len(df) // 4),
        'Features':  'TF-IDF + 15 hand',
    }
    ax6.set_title('Model Summary', color=TEXT, fontsize=12, pad=10)
    y_pos = 0.92
    for k, v in metrics.items():
        col = GREEN if k in ('Accuracy','ROC-AUC','F1-Score') else TEXT
        ax6.text(0.05, y_pos, k, fontsize=10, color=MUTED, transform=ax6.transAxes)
        ax6.text(0.62, y_pos, v, fontsize=10, color=col,  transform=ax6.transAxes, fontweight='bold')
        y_pos -= 0.115

    out_path = '/mnt/user-data/outputs/phishing_detection_results.png'
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor=DARK)
    plt.close()
    print(f"\n📊 Visualization saved → {out_path}")
    return out_path

# ─────────────────────────────────────────────
# 6.  DEMO CLASSIFIER
# ─────────────────────────────────────────────

def demo_classify(detector):
    test_cases = [
        ("URGENT: Your PayPal account has been limited! Verify at http://paypal-confirm.scam-site.xyz/verify NOW or lose access!", True),
        ("Hi team, the all-hands meeting is tomorrow at 3 PM in Room A. Please review the agenda beforehand.", False),
        ("You've been selected for a FREE iPhone! Claim at http://free-iphone-winner.phish.tk/claim. Limited offer!", True),
        ("Your monthly invoice for June is attached. Payment is due by the 30th. Thank you for your business!", False),
        ("ALERT: Unusual login detected on your bank account! Confirm identity http://bank-security.ru/confirm immediately!", True),
    ]

    print("\n" + "="*60)
    print("   LIVE CLASSIFICATION DEMO")
    print("="*60)

    results = []
    for email, is_phishing in test_cases:
        proba = detector.predict_proba([email])[0]
        pred  = detector.predict([email])[0]
        label = "🔴 PHISHING" if pred == 1 else "🟢 SAFE"
        correct = (pred == 1) == is_phishing
        confidence = proba[1] if pred == 1 else proba[0]
        status = "✅" if correct else "❌"
        print(f"\n{status} {label}  (confidence: {confidence*100:.1f}%)")
        print(f"   {email[:80]}{'...' if len(email)>80 else ''}")
        results.append({
            "email": email[:80], "prediction": "Phishing" if pred==1 else "Safe",
            "confidence": round(float(confidence*100), 1), "correct": bool(correct)
        })
    return results

# ─────────────────────────────────────────────
# 7.  EXPORT RESULTS JSON
# ─────────────────────────────────────────────

def export_results(accuracy, roc_auc, cm, demo_results):
    summary = {
        "model": "GradientBoostingClassifier",
        "feature_pipeline": "TF-IDF (bigrams, 3000 features) + 15 handcrafted features",
        "accuracy": round(accuracy * 100, 2),
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": {
            "true_negatives":  int(cm[0][0]),
            "false_positives": int(cm[0][1]),
            "false_negatives": int(cm[1][0]),
            "true_positives":  int(cm[1][1]),
        },
        "demo_classifications": demo_results
    }
    path = '/mnt/user-data/outputs/phishing_model_results.json'
    with open(path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\n💾 Results JSON saved → {path}")
    return path

# ─────────────────────────────────────────────
# 8.  MAIN
# ─────────────────────────────────────────────

if __name__ == '__main__':
    detector, X_test, y_test, y_pred, y_proba, cm, accuracy, roc_auc, df = train_and_evaluate()
    plot_path  = plot_results(cm, accuracy, roc_auc, y_test, y_proba, df)
    demo_res   = demo_classify(detector)
    json_path  = export_results(accuracy, roc_auc, cm, demo_res)

    print("\n" + "="*60)
    print("   PROJECT COMPLETE")
    print("="*60)
    print(f"\n   Accuracy : {accuracy*100:.1f}%")
    print(f"   ROC-AUC  : {roc_auc:.4f}")
    print(f"\n   Outputs:")
    print(f"   • phishing_detection_results.png  — full visualization")
    print(f"   • phishing_model_results.json     — metrics & demo results")
    print("="*60 + "\n")
