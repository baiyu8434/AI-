%matplotlib qt5

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_absolute_percentage_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')
from datetime import datetime, timedelta
import json
import os

plt.rcParams['font.sans-serif'] = ['SimSun']
plt.rcParams['axes.unicode_minus'] = False

# ===== 配置設置 =====
HISTORY_FILE = 'robot_history.json'
MODEL_DIR = 'models'
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

# ===== 數據處理函數 =====
def download_stock_data(ticker, end_date="2025-06-02"):
    """下載股票數據 - 保留日期索引，到指定日期為止"""
    # 計算開始日期（往前推200天以確保有足夠數據）
    end_dt = datetime.strptime(end_date, '%Y-%m-%d')
    start_dt = end_dt - timedelta(days=200)
    start_date = start_dt.strftime('%Y-%m-%d')
    
    data = yf.download(ticker, start=start_date, end=end_date, progress=False)
    return data[['Close']]

def create_sequence(data, seq_length):
    x, y = [], []
    for i in range(len(data) - seq_length):
        x.append(data[i:i + seq_length])
        y.append(data[i + seq_length])
    return np.array(x), np.array(y)

def build_model(x_train, y_train, x_test, y_test, layers=2, lstm_units=15, dropout=0.2):
    """動態建立模型 - 根據精度自動調整參數"""
    model = Sequential()
    model.add(LSTM(lstm_units, return_sequences=True, input_shape=(x_train.shape[1], 1)))
    model.add(Dropout(dropout))
    for _ in range(layers - 1):
        model.add(LSTM(lstm_units, return_sequences=(_ < layers - 2)))
        model.add(Dropout(dropout))
    model.add(Dense(1))
    
    model.compile(optimizer="adam", loss="mse")
    model.fit(x_train, y_train, epochs=15, batch_size=32, 
              validation_data=(x_test, y_test), callbacks=[EarlyStopping(monitor='val_loss', patience=3)], verbose=0)
    return model

def evaluate(model, x_test, y_test, scaler):
    pred = model.predict(x_test, verbose=0)
    y_actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    y_pred = scaler.inverse_transform(pred).flatten()
    pred_change = float((y_pred[-1] - y_pred[0]) / y_pred[0] * 100)
    r2 = float(r2_score(y_actual, y_pred))
    mape = float(mean_absolute_percentage_error(y_actual, y_pred))
    return y_actual, y_pred, pred_change, r2, mape

def predict_future_from_base(model, x_test_data, scaler, base_price, days=10):
    """從基準價格預測未來N天"""
    predictions = []
    
    # 從模型的最後預測開始
    last_pred = model.predict(x_test_data[-1:], verbose=0)[0, 0]
    predictions.append(last_pred)
    
    # 簡單預測：基於最後的趨勢
    for i in range(1, days):
        if i > 1:
            trend = predictions[-1] - predictions[-2]
        else:
            trend = predictions[-1] - last_pred
        next_pred = predictions[-1] + trend * 0.95  # 衰減趨勢
        predictions.append(next_pred)
    
    # 反歸一化所有預測
    predictions = np.array(predictions).reshape(-1, 1)
    predictions = scaler.inverse_transform(predictions).flatten()
    
    # ✅ 以 base_price 為起點調整預測值
    # 計算預測的相對變化，然後應用到實際的基準價格
    pred_change = predictions[-1] - predictions[0]
    adjusted_pred = base_price + pred_change / len(predictions) * np.arange(1, len(predictions) + 1)
    
    return adjusted_pred

def trading(prices, pred):
    balance = 1000000
    stocks = 0
    for i in range(1, len(pred)):
        if pred[i] > pred[i-1]:
            buy = int(balance / prices[i])
            if buy > 0:
                balance -= buy * prices[i]
                stocks += buy
        elif pred[i] < pred[i-1] and stocks > 0:
            balance += stocks * prices[i]
            stocks = 0
    final = balance + stocks * prices[-1]
    roi = float((final - 1000000) / 1000000 * 100)
    return roi

def load_history():
    """載入機器人歷史記錄"""
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r') as f:
            return json.load(f)
    return {}

def save_history(history):
    """儲存機器人歷史記錄"""
    with open(HISTORY_FILE, 'w') as f:
        json.dump(history, f, indent=2)

def analyze_error_and_adjust(ticker, stock_name, history, current_metrics):
    """根據誤差分析並建議模型調整"""
    if len(history) < 3:
        return {'lstm_units': 15, 'layers': 2, 'dropout': 0.2, 'reason': '數據不足，使用默認參數'}
    
    recent_mape = [h['mape'] for h in history[-3:] if 'mape' in h]
    if len(recent_mape) == 0:
        return {'lstm_units': 15, 'layers': 2, 'dropout': 0.2, 'reason': '無歷史數據，使用默認參數'}
    
    avg_mape = np.mean(recent_mape)
    trend = 'improving' if recent_mape[-1] < np.mean(recent_mape[:-1]) else 'declining'
    
    adjustment = {'lstm_units': 15, 'layers': 2, 'dropout': 0.2}
    reason = []
    
    # 根據MAPE誤差調整
    if avg_mape > 0.1:  # 誤差 > 10%
        adjustment['lstm_units'] = 20
        adjustment['layers'] = 3
        adjustment['dropout'] = 0.3
        reason.append('誤差過高，增加模型複雜度')
    elif avg_mape > 0.05 and trend == 'declining':  # 誤差 5-10% 且下降趨勢
        adjustment['dropout'] = 0.25
        reason.append('誤差下降中，輕微增加正則化')
    elif avg_mape < 0.03:  # 誤差 < 3%
        adjustment['lstm_units'] = 12
        adjustment['layers'] = 2
        adjustment['dropout'] = 0.15
        reason.append('模型表現優秀，簡化參數')
    
    return {**adjustment, 'reason': ' | '.join(reason) if reason else '保持當前參數'}

# ===== 主程式 =====
stocks_info = {"台積電": "2330.TW", "鴻海": "2317.TW"}
history = load_history()
today_str = datetime.now().strftime('%Y-%m-%d')
analysis_date = "2025-06-02"  # ✅ 分析日期設定為 6/2
analysis_date_obj = datetime.strptime(analysis_date, '%Y-%m-%d').date()
tomorrow = (analysis_date_obj + timedelta(days=1)).strftime('%Y-%m-%d')

if today_str not in history:
    history[today_str] = {}

results = []
comparisons = []

print("\n🤖 台股AI機器人分析系統 - 動態更新".center(70))
print("="*70)
print(f"📅 分析日期: {analysis_date}\n")

for stock_name, ticker in stocks_info.items():
    print(f"📈 分析 {stock_name}...", end=" ")
    
    # ✅ 下載到 6/2 為止的數據
    data = download_stock_data(ticker, end_date=analysis_date)
    data_values = data.values
    
    if len(data_values) < 50:
        print(f"❌ 數據不足\n")
        continue
    
    # ✅ 保留最後90天的日期索引
    data_last_90 = data.iloc[-90:]
    dates_last_90 = data_last_90.index.tolist()
    dates_last_90_date = [pd.Timestamp(d).date() for d in dates_last_90]
    
    # ✅ 取得 6/2 當天的實際股價
    last_price_62 = float(data_values[-1][0])
    
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(data_values[-90:])
    x, y = create_sequence(scaled, 15)
    x = np.expand_dims(x, axis=2)
    
    split = int(len(x) * 0.7)
    
    # ✅ 計算測試集對應的日期
    test_start_idx = split + 15
    test_dates = dates_last_90_date[test_start_idx:]
    
    # 獲取前一天的記錄（若存在）
    prev_metrics = None
    dates = sorted([d for d in history.keys() if d != today_str])
    if dates:
        last_date = dates[-1]
        if stock_name in history[last_date]:
            prev_metrics = history[last_date][stock_name]
    
    # 根據誤差分析調整參數
    stock_history = history.get(stock_name, []) if isinstance(history.get(stock_name), list) else []
    adjustment = analyze_error_and_adjust(ticker, stock_name, stock_history, prev_metrics)
    
    print(f"\n  ⚙️  {adjustment['reason']}")
    
    # 建立新模型
    model = build_model(x[:split], y[:split], x[split:], y[split:], 
                        layers=adjustment['layers'], 
                        lstm_units=adjustment['lstm_units'],
                        dropout=adjustment['dropout'])
    
    # 評估模型
    y_actual, y_pred, pred_change, r2, mape = evaluate(model, x[split:], y[split:], scaler)
    roi = trading(y_actual, y_pred)
    
    # ✅ 從 6/2 實際價格開始預測未來10天
    future_pred = predict_future_from_base(model, x[split:], scaler, last_price_62, days=10)
    
    # ✅ 計算未來10天的日期（從 6/3 開始）
    future_dates = [analysis_date_obj + timedelta(days=i+1) for i in range(10)]
    
    # 計算預測準確率改進
    improvement = None
    if prev_metrics:
        prev_mape = prev_metrics['mape']
        improvement = ((prev_mape - mape) / prev_mape * 100) if prev_mape > 0 else 0
    
    advice = "買入" if pred_change > 0 else "減持"
    
    current_data = {
        'stock': stock_name,
        'pred_change': float(pred_change),
        'roi': float(roi),
        'r2': float(r2),
        'mape': float(mape),
        'advice': advice,
        'adjustment': adjustment,
        'improvement': float(improvement) if improvement else None,
        'y_actual': y_actual.tolist(),
        'y_pred': y_pred.tolist(),
        'future_pred': future_pred.tolist(),
        'test_dates': [d.strftime('%Y-%m-%d') for d in test_dates],
        'future_dates': [d.strftime('%Y-%m-%d') for d in future_dates],
        'last_price_62': last_price_62
    }
    
    history[today_str][stock_name] = current_data
    results.append(current_data)
    
    # 對比信息
    if prev_metrics:
        comparison = {
            'stock': stock_name,
            'prev_mape': prev_metrics['mape'],
            'curr_mape': mape,
            'improvement': improvement,
            'prev_r2': prev_metrics['r2'],
            'curr_r2': r2
        }
        comparisons.append(comparison)
    
    print(f"  ✅ 完成")
    print(f"     6/2 實際價格: {last_price_62:.2f}")
    print(f"     R²: {r2:.4f} | MAPE: {mape:.4f} | 漲幅預測: {pred_change:+.2f}%")
    if improvement is not None:
        print(f"     精度改進: {improvement:+.2f}%\n")

save_history(history)
print("="*70)

# ===== 整合圖表 - 一張大圖 =====
if results:
    # ✅ 增加圖表寬度避免日期標籤重疊
    fig = plt.figure(figsize=(24, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.25)

    fig.suptitle('🤖 台股AI機器人分析系統 - 完整分析圖表', fontsize=16, fontweight='bold', y=0.98)

    stocks_list = [r['stock'] for r in results]
    pred_pct = [r['pred_change'] for r in results]
    roi_pct = [r['roi'] for r in results]
    r2_scores = [r['r2'] for r in results]
    mape_scores = [r['mape'] for r in results]
    colors = ['blue', 'green']

    # ===== 第1行：統計指標 =====
    # 子圖1: 預測漲幅
    ax1 = fig.add_subplot(gs[0, 0])
    bars1 = ax1.bar(stocks_list, pred_pct, color=['green' if x > 0 else 'red' for x in pred_pct], alpha=0.7, edgecolor='black', linewidth=2)
    ax1.set_title('📊 預測漲幅 (%)', fontweight='bold', fontsize=13)
    ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    ax1.grid(True, alpha=0.3, axis='y')
    margin = (max(pred_pct) - min(pred_pct)) * 0.2 if max(pred_pct) != min(pred_pct) else 2
    ax1.set_ylim(min(pred_pct)-margin, max(pred_pct)+margin)
    
    # ✅ 在長條上方顯示數值 - 更顯眼
    for bar, v in zip(bars1, pred_pct):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height, f'{v:+.2f} %', 
                 ha='center', va='bottom', fontweight='bold', fontsize=12, color='darkred',
                 bbox=dict(boxstyle='round,pad=0.4', facecolor='yellow', alpha=0.8, edgecolor='red', linewidth=2))

    # 子圖2: ROI & R² & MAPE
    ax2 = fig.add_subplot(gs[0, 1])
    x_pos = np.arange(len(stocks_list))
    width = 0.25
    bars_roi = ax2.bar(x_pos - width, roi_pct, width, label='ROI (%)', color='skyblue', edgecolor='black', linewidth=1.5)
    bars_r2 = ax2.bar(x_pos, [r*100 for r in r2_scores], width, label='R² (×100)', color='lightgreen', edgecolor='black', linewidth=1.5)
    bars_mape = ax2.bar(x_pos + width, [m*100 for m in mape_scores], width, label='MAPE (×100)', color='salmon', edgecolor='black', linewidth=1.5)
    
    ax2.set_title('📈 性能指標對比', fontweight='bold', fontsize=13)
    ax2.set_ylabel('數值', fontsize=11, fontweight='bold')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(stocks_list, fontsize=11, fontweight='bold')
    ax2.legend(fontsize=10, loc='upper right', framealpha=0.95)
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    
    # ✅ 在每根長條上方顯示數值 - 更顯眼
    for bars, color in zip([bars_roi, bars_r2, bars_mape], ['darkblue', 'darkgreen', 'darkred']):
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height, f'{height:.1f}', 
                     ha='center', va='bottom', fontweight='bold', fontsize=9, color=color,
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='lightyellow', alpha=0.85, edgecolor=color, linewidth=1.5))

    # ===== 第2行：實際vs預測 + 未來10天 =====
    # 子圖3: 實際vs預測 至 6/2
    ax3 = fig.add_subplot(gs[1, 0])
    for idx, r in enumerate(results):
        # ✅ 取前9個數據點 + 6/2 的實際價格
        y_actual_recent = list(r['y_actual'][-9:]) + [r['last_price_62']]
        y_pred_recent = list(r['y_pred'][-9:]) + [r['y_pred'][-1]]
        
        # 使用實際的測試集日期
        test_dates_list = [datetime.strptime(d, '%Y-%m-%d').date() for d in r['test_dates']]
        dates_recent = list(test_dates_list[-9:]) + [analysis_date_obj]
        
        # ✅ 使用簡單的 X 軸座標 (0, 1, 2, ...)
        x_coords = list(range(len(dates_recent)))
        
        ax3.plot(x_coords, y_actual_recent, color=colors[idx], linestyle='-', linewidth=2.5, 
                 label=f"{r['stock']} 實際", alpha=0.9, marker='o', markersize=6)
        ax3.plot(x_coords, y_pred_recent, color=colors[idx], linestyle='--', linewidth=2.5, 
                 label=f"{r['stock']} 預測", alpha=0.6, marker='s', markersize=6)

    ax3.set_title('💹 實際 vs 預測 至 6/2', fontweight='bold', fontsize=13)
    ax3.set_ylabel('股價', fontsize=11, fontweight='bold')
    ax3.set_xlabel('日期 (月/日)', fontsize=11, fontweight='bold')
    ax3.legend(loc='best', fontsize=10, framealpha=0.95)
    ax3.grid(True, alpha=0.4, linestyle='--')
    
    # ✅ 設置 X 軸標籤 - 直接用日期文字
    if results and len(results) > 0:
        r = results[0]
        test_dates_list = [datetime.strptime(d, '%Y-%m-%d').date() for d in r['test_dates']]
        dates_recent = list(test_dates_list[-9:]) + [analysis_date_obj]
        date_labels = [d.strftime('%m/%d') for d in dates_recent]
        
        ax3.set_xticks(range(len(date_labels)))
        ax3.set_xticklabels(date_labels, fontsize=10, fontweight='bold', color='black')
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=90, ha='right')

    # 子圖4: 未來10天預測 從 6/3 開始 基於 6/2 實際價格
    ax4 = fig.add_subplot(gs[1, 1])
    for idx, r in enumerate(results):
        future_dates_list = [datetime.strptime(d, '%Y-%m-%d').date() for d in r['future_dates']]
        # ✅ 使用簡單的 X 軸座標
        x_coords = list(range(len(r['future_pred'])))
        ax4.plot(x_coords, r['future_pred'], color=colors[idx], linestyle='-', linewidth=2.5, 
                 label=f"{r['stock']} 預測", marker='o', markersize=6, alpha=0.8)

    ax4.set_title('🔮 未來預測 (從 6/3 開始) 基於 6/2 實際價格', fontweight='bold', fontsize=13)
    ax4.set_ylabel('預測股價', fontsize=11, fontweight='bold')
    ax4.set_xlabel('日期 (月/日)', fontsize=11, fontweight='bold')
    ax4.legend(loc='best', fontsize=10, framealpha=0.95)
    ax4.grid(True, alpha=0.4, linestyle='--')
    
    # ✅ 設置未來日期標籤
    if results and len(results) > 0:
        r = results[0]
        future_dates_list = [datetime.strptime(d, '%Y-%m-%d').date() for d in r['future_dates']]
        future_labels = [d.strftime('%m/%d') for d in future_dates_list]
        
        ax4.set_xticks(range(len(future_labels)))
        ax4.set_xticklabels(future_labels, fontsize=10, fontweight='bold', color='black')
        plt.setp(ax4.xaxis.get_majorticklabels(), rotation=90, ha='right')

    plt.tight_layout()  # 自動調整布局避免標籤被切割
    plt.show()

    # ===== 輸出統計表和對比報告 =====
    print("\n" + "="*90)
    print("📊 當日統計結果".center(90))
    print("="*90)

    df = pd.DataFrame([{
        '股票': r['stock'],
        '6/2實際價格': f"{r['last_price_62']:.2f}",
        '預測漲幅': f"{r['pred_change']:+.2f}%",
        'ROI': f"{r['roi']:+.2f}%",
        'R²': f"{r['r2']:.4f}",
        'MAPE': f"{r['mape']:.4f}",
        '建議': r['advice']
    } for r in results])

    print(df.to_string(index=False))

    if comparisons:
        print("\n" + "="*90)
        print("📈 前後對比報告 (與前一交易日)".center(90))
        print("="*90)
        for comp in comparisons:
            improvement = comp['improvement']
            trend = "✅ 改進" if improvement > 0 else "⚠️ 下降"
            print(f"\n【{comp['stock']}】{trend}")
            print(f"  MAPE: {comp['prev_mape']:.4f} → {comp['curr_mape']:.4f} ({improvement:+.2f}% 改進)")
            print(f"  R²:   {comp['prev_r2']:.4f} → {comp['curr_r2']:.4f}")

    print("\n" + "="*90)
    print("💾 數據已保存 | 記錄天數: " + str(len(history)))
    print("="*90)
    print("\n✅ 機器人分析完成!")
