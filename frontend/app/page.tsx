"use client";

import { useState } from "react";
import axios from "axios";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceArea,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  Activity,
  TrendingUp,
  TrendingDown,
  AlertCircle,
  ArrowUp,
  ArrowDown,
  Calendar,
  Clock,
  Zap
} from "lucide-react";

type HistoryItem = {
  date: string;
  price: number;
  state: number;
  state_desc: string;
};

type ForecastData = {
  next_day_price: number;
  direction: string;
  confidence: string;
};

type ForecastCone = {
  upper_bound: number[];
  lower_bound: number[];
  mean_path: number[];
};

type RiskMetrics = {
  var_95: number;
  var_99: number;
  risk_level: string;
};

type SentimentModel = {
  score: number;
  status: string;
  news_headlines: string[];
};

type PredictionResponse = {
  ticker: string;
  timeframe: string;
  last_price: number;
  state: number;
  description: string;
  state_desc: string;
  forecast: ForecastData;
  rsi: number;
  market_entropy: number;
  risk_metrics: RiskMetrics;
  sentiment_analysis: SentimentModel;
  forecast_cone: ForecastCone;
  history: HistoryItem[];
};

const TIMEFRAMES = [
  { id: 'daily', label: 'Daily' },
  { id: 'weekly', label: 'Weekly' },
  { id: 'monthly', label: 'Monthly' },
  { id: 'quarterly', label: 'Quarterly' },
  { id: 'yearly', label: 'Yearly' },
];

export default function Home() {
  const [ticker, setTicker] = useState("BBCA.JK");
  const [timeframe, setTimeframe] = useState("daily");
  const [data, setData] = useState<PredictionResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleAnalyze = async (tf: string = timeframe) => {
    setLoading(true);
    setError(null);
    setData(null);

    try {
      const apiUrl = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";
      const response = await axios.post(`${apiUrl}/predict`, {
        ticker: ticker,
        timeframe: tf
      });
      setData(response.data);
    } catch (err: any) {
      setError(
        err.response?.data?.detail || "Gagal mengambil data. Cek server backend."
      );
    } finally {
      setLoading(false);
    }
  };

  const handleTimeframeChange = (newTimeframe: string) => {
    setTimeframe(newTimeframe);
    handleAnalyze(newTimeframe);
  };

  // Helper for highlighting RSI
  const getRSIColor = (val: number) => {
    if (val > 70) return "text-red-400"; // Overbought
    if (val < 30) return "text-green-400"; // Oversold
    return "text-white";
  };

  // Helper for formatting X Axis
  const formatXAxis = (dateStr: string) => {
    if (timeframe === 'yearly') return dateStr.slice(0, 4); // YYYY
    if (timeframe === 'quarterly' || timeframe === 'monthly') return dateStr.slice(0, 7); // YYYY-MM
    return dateStr.slice(5); // MM-DD
  };

  // Generate Future Dates & Combined Data
  const getChartData = () => {
    if (!data) return [];

    const combined = [];

    // 1. History
    data.history.forEach(item => {
      combined.push({
        date: item.date,
        price: item.price,
        state_desc: item.state_desc,
        type: 'history'
      });
    });

    // 2. Forecast (Append 30 days)
    const lastDate = new Date(data.history[data.history.length - 1].date);

    for (let i = 0; i < 30; i++) {
      const nextDate = new Date(lastDate);
      if (timeframe === 'daily') nextDate.setDate(lastDate.getDate() + i + 1);
      else if (timeframe === 'weekly') nextDate.setDate(lastDate.getDate() + (i + 1) * 7);
      else nextDate.setMonth(lastDate.getMonth() + i + 1); // Approx for others

      combined.push({
        date: nextDate.toISOString().split('T')[0],
        mean: data.forecast_cone.mean_path[i],
        cone: [data.forecast_cone.lower_bound[i], data.forecast_cone.upper_bound[i]],
        type: 'forecast'
      });
    }
    return combined;
  };

  const chartData = getChartData();

  return (
    <div className="min-h-screen bg-gray-900 text-white font-sans p-8">
      <div className="max-w-6xl mx-auto space-y-8">

        {/* Header */}
        <div className="flex items-center justify-between">
          <div className="flex items-center space-x-3">
            <Activity className="w-8 h-8 text-blue-400" />
            <h1 className="text-3xl font-bold bg-gradient-to-r from-blue-400 to-purple-500 bg-clip-text text-transparent">
              HMM Quant Fund System
            </h1>
          </div>
          <div className="text-xs text-gray-400 border border-gray-700 px-3 py-1 rounded-full">
            System v2.0 (Entropy + GBM)
          </div>
        </div>

        {/* Control Panel */}
        <div className="bg-gray-800 p-6 rounded-xl border border-gray-700 shadow-lg space-y-4">
          <div className="flex flex-col sm:flex-row gap-4 items-center">
            <div className="relative flex-1 w-full">
              <div className="absolute inset-y-0 left-0 pl-3 flex items-center pointer-events-none">
                <Calendar className="h-5 w-5 text-gray-400" />
              </div>
              <input
                type="text"
                value={ticker}
                onChange={(e) => setTicker(e.target.value.toUpperCase())}
                placeholder="Kode Saham (e.g. BBCA.JK)"
                className="w-full bg-gray-900 border border-gray-600 rounded-lg pl-10 pr-4 py-3 text-lg focus:ring-2 focus:ring-blue-500 outline-none transition"
              />
            </div>

            <button
              onClick={() => handleAnalyze(timeframe)}
              disabled={loading}
              className={`w-full sm:w-auto px-8 py-3 rounded-lg font-semibold text-lg transition shadow-lg ${loading
                ? "bg-gray-600 cursor-not-allowed"
                : "bg-blue-600 hover:bg-blue-500 active:scale-95"
                }`}
            >
              {loading ? "Menganalisis..." : "Analisis"}
            </button>
          </div>

          {/* Timeframe Selector */}
          <div className="flex flex-wrap gap-2">
            {TIMEFRAMES.map((tf) => (
              <button
                key={tf.id}
                onClick={() => handleTimeframeChange(tf.id)}
                className={`px-4 py-2 rounded-full text-sm font-medium transition-all duration-200 border ${timeframe === tf.id
                  ? "bg-blue-600 border-blue-500 text-white shadow-lg shadow-blue-500/25"
                  : "bg-gray-900 border-gray-700 text-gray-400 hover:border-gray-500 hover:text-gray-200"
                  }`}
              >
                {tf.label}
              </button>
            ))}
          </div>
        </div>

        {/* Error Message */}
        {error && (
          <div className="bg-red-900/50 border border-red-500 p-4 rounded-lg flex items-center space-x-3 text-red-200">
            <AlertCircle className="w-6 h-6" />
            <span>{error}</span>
          </div>
        )}

        {/* Results */}
        {data && (
          <div className="space-y-6 animate-fade-in">

            {/* Cards Grid */}
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">

              {/* 1. Market Status Card */}
              <div className={`p-6 rounded-2xl border-2 flex flex-col items-center justify-center text-center shadow-lg relative ${data.description === "Bullish" ? "border-green-500 bg-green-900/20" : data.description === "Bearish" ? "border-red-500 bg-red-900/20" : "border-yellow-500 bg-yellow-900/20"}`}>
                <h3 className="text-sm text-gray-400 uppercase tracking-widest mb-2 font-semibold">Market Regime</h3>
                <span className={`text-2xl font-black tracking-tight ${data.description === "Bullish" ? "text-green-400" : data.description === "Bearish" ? "text-red-400" : "text-yellow-400"}`}>
                  {data.description.toUpperCase()}
                </span>
                <div className="mt-4 text-gray-300 text-xs bg-gray-800/80 px-3 py-1 rounded-full">
                  IDR {data.last_price.toLocaleString()}
                </div>
              </div>

              {/* 2. RSI Momentum Card */}
              <div className="p-6 rounded-2xl border border-gray-700 bg-gray-800 flex flex-col items-center justify-center text-center shadow-lg">
                <h3 className="text-sm text-gray-400 uppercase tracking-widest mb-2 font-semibold">Momentum (RSI)</h3>
                <span className={`text-3xl font-bold ${getRSIColor(data.rsi)}`}>
                  {data.rsi.toFixed(2)}
                </span>
                <span className="text-xs text-gray-500 mt-2">
                  {data.rsi > 70 ? "Overbought Zone" : data.rsi < 30 ? "Oversold Zone" : "Neutral Zone"}
                </span>
              </div>

              {/* 3. Entropy Risk Card */}
              <div className="p-6 rounded-2xl border border-gray-700 bg-gray-800 flex flex-col items-center justify-center text-center shadow-lg relative overflow-hidden">
                <div className="absolute top-0 right-0 p-2 opacity-5"><Zap className="w-20 h-20" /></div>
                <h3 className="text-sm text-gray-400 uppercase tracking-widest mb-2 font-semibold">Market Uncertainty</h3>
                <span className={`text-3xl font-bold ${data.market_entropy > 0.8 ? "text-red-400" : "text-blue-400"}`}>
                  {data.market_entropy.toFixed(3)}
                </span>
                <span className="text-xs text-gray-500 mt-2">
                  Shannon Entropy (Bits)
                </span>
                <div className={`mt-2 text-[10px] px-2 py-0.5 rounded border ${data.market_entropy > 0.8 ? "border-red-500 text-red-400" : "border-blue-500 text-blue-400"}`}>
                  {data.market_entropy > 0.8 ? "HIGH UNCERTAINTY" : "STABLE"}
                </div>
              </div>

              {/* 3c. Market Sentiment (News) Card */}
              <div className="p-6 rounded-2xl border border-gray-700 bg-gray-800 flex flex-col items-center justify-center text-center shadow-lg col-span-1 md:col-span-2 lg:col-span-1">
                <h3 className="text-sm text-gray-400 uppercase tracking-widest mb-2 font-semibold">Market Sentiment (News)</h3>

                {/* Gauge / Progress */}
                <div className="w-full bg-gray-700 h-3 rounded-full overflow-hidden mb-2 relative">
                  <div
                    className={`h-full ${data.sentiment_analysis.status === "Positive" ? "bg-green-500" : data.sentiment_analysis.status === "Negative" ? "bg-red-500" : "bg-blue-400"}`}
                    style={{ width: `${Math.max(0, Math.min(100, (data.sentiment_analysis.score + 1) / 2 * 100))}%`, transition: "width 1s ease-in-out" }}
                  ></div>
                  {/* Center Marker */}
                  <div className="absolute top-0 bottom-0 left-1/2 w-0.5 bg-white/20"></div>
                </div>

                <div className="flex justify-between w-full text-[10px] text-gray-500 mb-2">
                  <span>Neg (-1)</span>
                  <span>{data.sentiment_analysis.score.toFixed(2)}</span>
                  <span>Pos (+1)</span>
                </div>

                <div className={`text-lg font-bold ${data.sentiment_analysis.status === "Positive" ? "text-green-400" : data.sentiment_analysis.status === "Negative" ? "text-red-400" : "text-blue-400"}`}>
                  {data.sentiment_analysis.status}
                </div>

                {/* Headlines Teaser */}
                <div className="mt-3 w-full text-left space-y-1">
                  {data.sentiment_analysis.news_headlines.length > 0 ? (
                    data.sentiment_analysis.news_headlines.slice(0, 2).map((title, idx) => (
                      <p key={idx} className="text-[10px] text-gray-400 truncate border-l-2 border-gray-600 pl-2">
                        {title}
                      </p>
                    ))
                  ) : (
                    <p className="text-[10px] text-gray-500 italic text-center">No recent news found.</p>
                  )}
                </div>
              </div>

              {/* 3b. Risk Analysis (VaR) Card */}
              <div className="p-6 rounded-2xl border border-gray-700 bg-gray-800 flex flex-col items-center justify-center text-center shadow-lg relative overflow-hidden">
                <h3 className="text-sm text-gray-400 uppercase tracking-widest mb-2 font-semibold">Risk Analysis (VaR)</h3>
                <span className={`text-3xl font-bold ${data.risk_metrics.var_95 < -0.03 ? "text-red-400" :
                  data.risk_metrics.var_95 <= -0.01 ? "text-yellow-400" : "text-green-400"
                  }`}>
                  {(data.risk_metrics.var_95 * 100).toFixed(2)}%
                </span>
                <span className="text-xs text-gray-500 mt-2">
                  Max potential loss (95% conf.)
                </span>
                <div className={`mt-2 text-[10px] px-2 py-0.5 rounded border ${data.risk_metrics.risk_level === "High" ? "border-red-500 text-red-400" :
                  data.risk_metrics.risk_level === "Medium" ? "border-yellow-500 text-yellow-400" : "border-green-500 text-green-400"
                  }`}>
                  {data.risk_metrics.risk_level.toUpperCase()} RISK
                </div>
              </div>

              {/* 4. Forecast Card */}
              <div className="p-6 rounded-2xl border border-gray-700 bg-gray-800 flex flex-col items-center justify-center text-center shadow-lg">
                <h3 className="text-sm text-gray-400 uppercase tracking-widest mb-2 font-semibold flex items-center">
                  Prediction <span className="ml-1 text-[10px] bg-blue-600 text-white px-1 rounded">Next</span>
                </h3>
                <div className="flex items-baseline space-x-2">
                  <span className="text-xl font-bold">IDR {data.forecast.next_day_price.toLocaleString(undefined, { maximumFractionDigits: 0 })}</span>
                </div>
                <div className={`flex items-center space-x-1 mt-3 ${data.forecast.direction === "Naik" ? "text-green-400" : "text-red-400"}`}>
                  {data.forecast.direction === "Naik" ? <ArrowUp className="w-4 h-4" /> : <ArrowDown className="w-4 h-4" />}
                  <span className="font-bold">{data.forecast.confidence}</span>
                </div>
              </div>

            </div>

            {/* Main Quant Chart */}
            <div className="bg-gray-800 p-6 rounded-xl border border-gray-700 h-[500px] shadow-lg relative">
              <div className="flex justify-between items-center mb-6">
                <div>
                  <h3 className="text-xl font-semibold text-gray-200">Quant Analysis & Forecast</h3>
                  <p className="text-sm text-gray-500">Historical Regime + GBM Monte Carlo Simulation (30 Days)</p>
                </div>
                <div className="flex space-x-4 text-xs">
                  <div className="flex items-center"><span className="w-3 h-3 bg-green-500/20 mr-1 block"></span> Bullish Regime</div>
                  <div className="flex items-center"><span className="w-3 h-3 bg-red-500/20 mr-1 block"></span> Bearish Regime</div>
                  <div className="flex items-center"><span className="w-3 h-3 bg-purple-500/20 mr-1 block"></span> GBM Forecast Cone</div>
                </div>
              </div>

              <ResponsiveContainer width="100%" height="85%">
                <ComposedChart data={chartData}>
                  <defs>
                    <linearGradient id="colorPrice" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.5} />
                      <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
                    </linearGradient>
                  </defs>

                  <CartesianGrid strokeDasharray="3 3" stroke="#374151" vertical={false} />
                  <XAxis
                    dataKey="date"
                    stroke="#9ca3af"
                    tickFormatter={formatXAxis}
                    tick={{ fontSize: 10 }}
                    axisLine={false}
                    tickLine={false}
                    minTickGap={30}
                  />
                  <YAxis
                    stroke="#9ca3af"
                    domain={['auto', 'auto']}
                    tick={{ fontSize: 10 }}
                    axisLine={false}
                    tickLine={false}
                    tickFormatter={(val) => `${val / 1000}k`}
                  />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#111827", borderColor: "#374151", borderRadius: "8px" }}
                    itemStyle={{ color: "#e5e7eb" }}
                    labelStyle={{ color: "#9ca3af", marginBottom: "0.5rem" }}
                  />

                  {/* Historical State Bands */}
                  {data.history.map((item, index) => {
                    if (index < data.history.length - 1) {
                      const nextItem = data.history[index + 1];
                      let color = "transparent";
                      if (item.state_desc === "Bullish") color = "#22c55e"; // Green
                      if (item.state_desc === "Bearish") color = "#ef4444"; // Red

                      if (color !== "transparent") {
                        return (
                          <ReferenceArea
                            key={`ref-${index}`}
                            x1={item.date}
                            x2={nextItem.date}
                            fill={color}
                            fillOpacity={0.15}
                            strokeOpacity={0}
                          />
                        );
                      }
                    }
                    return null;
                  })}

                  {/* Forecast Cone Area (Range) */}
                  <Area
                    dataKey="cone"
                    stroke="none"
                    fill="#a855f7"
                    fillOpacity={0.15}
                    name="95% Confidence Interval"
                  />

                  {/* Historical Price Line */}
                  <Line
                    type="monotone"
                    dataKey="price"
                    stroke="#3b82f6"
                    strokeWidth={2}
                    dot={false}
                    name="Historical Price"
                    connectNulls
                  />

                  {/* Forecast Mean Path Line */}
                  <Line
                    type="monotone"
                    dataKey="mean"
                    stroke="#a855f7"
                    strokeWidth={2}
                    strokeDasharray="5 5"
                    dot={false}
                    name="GBM Forecast (Mean)"
                    connectNulls
                  />

                </ComposedChart>
              </ResponsiveContainer>
            </div>

          </div>
        )}
      </div>
    </div>
  );
}
