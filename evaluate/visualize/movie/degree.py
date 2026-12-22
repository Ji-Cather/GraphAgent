import networkx as nx
import numpy as np
from scipy.spatial.distance import jensenshannon
import os
import json
from scipy.stats import norm
import matplotlib.pyplot as plt

from functools import cmp_to_key
import pandas as pd
from datetime import datetime, date
    
def plot_degree_figures(G:nx.Graph,
                 save_dir:str,
                 graph_name:str):
    # plot_pk_k(G,save_dir,graph_name)
    # plot_k_t_movie(G,save_dir,graph_name)
    # plot_node_t_movie(G,save_dir,graph_name)
    plot_node_variance(G,save_dir,graph_name)
    



def plot_pk_k(G:nx.DiGraph,
            save_dir:str,
            graph_name:str):
    # 计算所有节点的出度
    import powerlaw
    from scipy.stats import kstest
    degree_list = [G.degree(n) for n in G.nodes()]
    
    degree_list = sorted(degree_list,reverse=True)
    plt.figure(figsize=(10, 6))
    # 使用powerlaw进行幂律分布拟合
    try:
        # results = powerlaw.Fit(list(degree_list), discrete=True,
        #                        fit_method="KS")

        results = powerlaw.Fit(list(degree_list), discrete=True,
                        fit_method="KS")
    except:
        pass
    
    alpha = results.power_law.alpha
    xmin = results.power_law.xmin
    sigma = results.power_law.sigma
    degree_list = list(filter(lambda x:x>xmin, degree_list))
    # 在图表中添加文本信息
    textstr = '\n'.join((
        r'$\alpha=%.2f$' % (alpha,),
        r'$\mathrm{x_{min}}=%.2f$' % (xmin,),
        r'$\sigma=%.2f$' % (sigma,)))
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    plt.text(0.8, 0.95, textstr, transform=plt.gca().transAxes, fontsize=14,
            verticalalignment='top', bbox=props)

    # 计算度分布
    degree_counts = np.bincount(degree_list)
    degrees = np.arange(len(degree_counts))
    results.plot_pdf(color='b', 
                    marker='o', 
                    label='Log-binned Data',)
    # results.plot_pdf(color='g',
    #                  marker='d',  linear_bins = True,
    #                  label='Linearly-binned Data',)
    # 拟合的幂律分布
    results.power_law.plot_pdf(color='r', 
                               linestyle='--', 
                               linewidth=2,
                               label='Power Law Fit, $\\alpha$ = {alpha:.2f}'.format(alpha=alpha))
    # 移除度为0的点
    degrees = degrees[degree_counts > 0]
    degree_counts = degree_counts[degree_counts > 0]


    # 使用双对数坐标系绘制度分布图
    # plt.loglog(degrees, degree_counts, 'bo', linewidth=2, markersize=8,label='Degree distribution')
    
    # plt.title('Log-Log Plot of Paper Citation Network Degree Distribution')
    plt.xlabel('Degree $k$', fontsize=16)  # 单独设置坐标轴标签字体大小
    plt.ylabel('PDF of Degree Distribution, $P(k)$', fontsize=16)  # 单独设置坐标轴标签字体大小
    plt.grid(True, which="major", ls="--")
    plt.show()
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    plt.savefig(os.path.join(save_dir,f"{graph_name}_degree.pdf"))
    plt.clf()

# def plot_pk_k_movie(G:nx.Graph,
#             save_dir:str,
#             graph_name:str):
    
    
#     # 计算所有节点的出度
#     if nx.is_directed(G):
#         # 计算所有节点的出度
#         nodes_of_part_1 = [n for n, d in G.nodes(data=True) if d['bipartite'] == 1]
#         in_degrees = [G.in_degree(n) for n in nodes_of_part_1]
#     else:
#         nodes_of_part_1 = [n for n, d in G.nodes(data=True) if d['bipartite'] == 1]
#         in_degrees = [G.degree(n) for n in nodes_of_part_1]
    
#     ratings = []
#     for target_node in nodes_of_part_1:
#         if isinstance(G,nx.DiGraph):
#             in_edges = G.in_edges(target_node, data=True)
#         else:
#             in_edges = G.edges(target_node, data=True)
#             # 计算入边上'rating'属性的平均值
#         sum_of_ratings = sum(attr['rating'] for _, _, attr in in_edges)
#         average_rating = sum_of_ratings / len(in_edges) if in_edges else float('nan')  # 注意避免除以0
#         ratings.append(average_rating)

#     # 计算度分布
#     # degree_counts = np.bincount(in_degrees)
#     # degrees = np.arange(len(degree_counts))
#     degree_bins = {}
#     for node, in_degree, avg_rating in zip(nodes_of_part_1, in_degrees, ratings):
#         if in_degree ==0:continue
#         if in_degree in degree_bins.keys():
#             degree_bins[in_degree].append([node,avg_rating])
#         # 如果degree不存在于bins中，创建一个新的键值对
#         else:
#             degree_bins[in_degree] = [[node,avg_rating]]

#     # 移除度为0的点
#     degree_bins = dict(sorted(degree_bins.items(), key=lambda x: x[0]))
#     avg_ratings = []
#     for degree, nodes in degree_bins.items():
#         avg_ratings.append(sum([node[1] for node in nodes]) / len(nodes))
    
#     degrees = list(degree_bins.keys())
#     degree_counts = [len(v) for v in degree_bins.values()]
#     average_rating = avg_ratings

#     # 创建一个新的图形和轴对象
#     # 使用双对数坐标系绘制度分布图
#     plt.figure(figsize=(10, 6))
#     fig, ax1 = plt.subplots()

#     # 绘制loglog图（左侧纵坐标）
#     ax1.loglog(degrees, degree_counts, 'b', linewidth=2, markersize=8)
#     ax1.set_xlabel('Degree (k)')
#     ax1.set_ylabel('Frequency (P(k))', color='b')

#     # 为了分别调整左右y轴的风格，修改刻度颜色
#     for tl in ax1.get_yticklabels():
#         tl.set_color('b')

#     # Optional: 添加图例
#     ax1.legend(loc='upper left')


#     # # 使用twinx()函数创建一个共享x轴但独立y轴的新轴对象（右侧纵坐标）
#     # ax2 = ax1.twinx()

#     # # 绘制scatter图（右侧纵坐标）
#     # ax2.scatter(degrees, average_rating, color='r', label='rating score')
#     # ax2.set_ylabel('average rating score', color='r')
#     # for tl in ax2.get_yticklabels():
#     #     tl.set_color('r')
#     # ax2.legend(loc='upper right')

    
    

#     if not os.path.exists(save_dir):
#         os.makedirs(save_dir)
#     plt.savefig(os.path.join(save_dir,f"{graph_name}_degree.pdf"))
#     plt.clf()


            
def compare_items_movie(item1, item2):
    item1 = item1[1]
    item2 = item2[1]
    date_1 = datetime.strptime(item1.get("timestamp"), "%Y%m%d")
    date_2 = datetime.strptime(item2.get("timestamp"), "%Y%m%d")
    return 1 if date_1 > date_2 else -1
    

def movie_daily_statistics(G):
    """Daily movie count and mean degree, on the full inclusive calendar.

    Directed graphs use movie in-degree. A date with no released movies is
    assigned count=0 and mean_degree=0; it is retained, never removed before
    Fourier analysis. This assumes the supplied graph is complete for its date
    range: missing records cannot be distinguished from zero-release dates.
    """
    rows = [
        (datetime.strptime(data["timestamp"], "%Y%m%d"),
         G.in_degree(node) if nx.is_directed(G) else G.degree(node))
        for node, data in G.nodes(data=True) if data.get("bipartite") == 1
    ]
    if not rows:
        return pd.DataFrame(columns=["count", "mean_degree"],
                            index=pd.DatetimeIndex([], name="timestamp"))
    frame = pd.DataFrame(rows, columns=["timestamp", "degree"])
    daily = frame.set_index("timestamp")["degree"].resample("1D").agg(["count", "mean"])
    return daily.rename(columns={"mean": "mean_degree"}).fillna(0)


def periodic_snr(values, sample_spacing=1.0, minimum_peak_fraction=0.5):
    """Estimate a resolved periodic peak's power SNR on equally spaced data.

    Remove the mean, then use a rectangular-window, one-sided periodogram.
    DC is excluded. Signal power is the strongest nonzero-frequency bin
    (bandwidth/resolution = 1 / (N * sample_spacing)); noise power is the sum
    of all remaining non-DC bins. The result is 10*log10(signal/noise) dB.
    A peak must account for more than ``minimum_peak_fraction`` of non-DC
    power to be called a dominant resolved periodic peak. This is an explicit
    concentration heuristic, not a statistical significance test. Off-bin frequencies can leak into
    the noise band. At least four samples and two non-DC bins are required.

    ``snr_db`` is None for insufficient/constant/no-dominant-peak series and
    +inf with status ``zero_noise`` for a resolved, noise-free periodic peak.
    Nonfinite samples are rejected; calendar gaps must be handled upstream.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("values must be a finite one-dimensional series")
    if not np.isfinite(sample_spacing) or sample_spacing <= 0:
        raise ValueError("sample_spacing must be positive and finite")
    if not 0.5 <= minimum_peak_fraction < 1:
        raise ValueError("minimum_peak_fraction must be in [0.5, 1)")
    size = len(values)
    result = {
        "status": "insufficient_samples", "snr_db": None,
        "peak_frequency": None, "period": None,
        "signal_power": 0.0, "noise_power": 0.0,
        "bin_width": 1.0 / (size * sample_spacing) if size else None,
        "frequencies": np.array([]), "power": np.array([]),
    }
    if size < 4:
        return result
    centered = values - np.mean(values)
    frequencies = np.fft.rfftfreq(size, d=sample_spacing)[1:]
    power = np.abs(np.fft.rfft(centered))[1:] ** 2 / size ** 2
    # Double positive frequencies with a negative-frequency partner, but not
    # the Nyquist bin (even N). Sum(power) equals the centered sample variance.
    power *= 2
    if size % 2 == 0:
        power[-1] /= 2
    result.update(frequencies=frequencies, power=power)
    if np.all(values == values[0]):
        result["status"] = "constant"
        return result
    total_power = float(np.sum(power))
    if total_power == 0:
        result["status"] = "constant"
        return result
    peak_index = int(np.argmax(power))
    signal_power = float(power[peak_index])
    noise_power = float(np.sum(np.delete(power, peak_index)))
    result.update(signal_power=signal_power, noise_power=noise_power,
                  peak_frequency=float(frequencies[peak_index]),
                  period=float(1 / frequencies[peak_index]))
    if signal_power / total_power <= minimum_peak_fraction:
        result["status"] = "no_dominant_peak"
        return result
    # Treat only floating-point roundoff as zero, rather than inventing a
    # finite score with an arbitrary epsilon in the noise denominator.
    if noise_power <= np.finfo(float).eps * size * total_power:
        result.update(status="zero_noise", snr_db=float("inf"), noise_power=0.0)
    else:
        result.update(status="ok", snr_db=float(10 * np.log10(signal_power / noise_power)))
    return result


def _normalized(values):
    values = np.asarray(values, dtype=float)
    span = np.ptp(values) if len(values) else 0
    return (values - values.min()) / span if span else np.zeros_like(values)


def plot_node_variance(G:nx.DiGraph,
            save_dir:str,
            graph_name:str):
    daily = movie_daily_statistics(G)
    result = periodic_snr(daily["mean_degree"].to_numpy())
    fig, (time_ax, spectrum_ax) = plt.subplots(2, 1, figsize=(6, 10))
    time_ax.bar(daily.index, _normalized(daily["count"]), color='skyblue', alpha=0.7)
    time_ax.set_xlabel('Time')
    time_ax.set_ylabel('Proportion of Movie Number', color='skyblue')
    time_ax.tick_params(axis='y', labelcolor='skyblue')
    degree_ax = time_ax.twinx()
    degree_ax.bar(daily.index, _normalized(daily["mean_degree"]), color='#000080')
    degree_ax.set_ylabel('Proportion of $k$', color='#000080')
    degree_ax.tick_params(axis='y', labelcolor='#000080')

    score = result["snr_db"]
    score_label = f"{score:.2f} dB" if score is not None else result["status"]
    if result["status"] == "zero_noise":
        score_label += " (zero noise)"
    label = f"Degree power, SNR = {score_label}"
    if len(result["frequencies"]):
        spectrum_ax.stem(result["frequencies"], result["power"], 'b',
                         markerfmt=" ", basefmt="-b", label=label)
    else:
        spectrum_ax.plot([], [], label=label)
    spectrum_ax.legend()
    spectrum_ax.set_xlabel('Frequency (cycles/day)')
    spectrum_ax.set_ylabel('Power per frequency bin')
    spectrum_ax.set_title('Mean-centered degree spectrum (daily, zero-filled gaps)')
    spectrum_ax.grid(True)
    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(os.path.join(save_dir, f"{graph_name}_movie_day.pdf"))
    plt.close(fig)
    print(f"SNR: {graph_name}: {result['status']}, {score_label}")
    return result


def plot_node_t_movie(G:nx.DiGraph,
            save_dir:str,
            graph_name:str):
    nodes_of_part_1 = list(filter(lambda d:d[1]['bipartite'] == 1, G.nodes(data=True)))
    # 按照node的time进行排序

    nodes = sorted(nodes_of_part_1, key=cmp_to_key(compare_items_movie))

    data = {
        'node_id': [node[0] for node in nodes],
        'timestamp': [datetime.strptime(node[1].get("timestamp"),
                                        "%Y%m%d") for node in nodes]
    }

    df = pd.DataFrame(data)

    # 将时间字符串转换为pandas的datetime类型
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # 选择合适的时间间隔，比如，按天、按周、按月分箱
    # 这里以按天为例，设置'1D'表示按天分箱
    # 你可以根据需要设置为'7D', '1M', '1Y'等

    # 使用pd.Grouper进行分箱，然后计数
    # 'freq'参数定义分箱的频率
    grouped = df.groupby(pd.Grouper(key='timestamp', freq='1D'))

    # 进行计数
    count_per_bin = grouped['node_id'].count()
    normalized_values = (count_per_bin.values - count_per_bin.values.min()) / (count_per_bin.values.max() - count_per_bin.values.min())

    # 开始绘图
    plt.figure(figsize=(10, 6))  # 可以调整画布大小

    plt.bar(count_per_bin.index, normalized_values, color='skyblue')

    # 添加标题和标签
    plt.title('Node Count per Day')
    plt.xlabel('Time')
    plt.ylabel('Proportion of Movie Number')

    # 优化x轴日期标签显示
    plt.gcf().autofmt_xdate()

    # 显示网格
    plt.grid(True, which="both", ls="--")
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    plt.savefig(os.path.join(save_dir,f"{graph_name}_movie_day.pdf"))
    plt.clf()
    

def plot_k_t_movie(G:nx.DiGraph,
            save_dir:str,
            graph_name:str):
    nodes_of_part_1 = list(filter(lambda d:d[1]['bipartite'] == 1, G.nodes(data=True)))
    # 按照node的time进行排序

    nodes = sorted(nodes_of_part_1, key=cmp_to_key(compare_items_movie))
    
    node_indexs = [node[0] for node in nodes]
    
    # 计算度分布
    if nx.is_directed(G):
        degrees = [G.in_degree(n) for n in node_indexs]
    else:
        degrees = [G.degree(n) for n in node_indexs]
    
    
    data = {
        'timestamp': [datetime.strptime(node[1].get("timestamp"),
                                        "%Y%m%d") for node in nodes],
        'degree': degrees
    }

    # 创建DataFrame
    df = pd.DataFrame(data)
    # 使用双对数坐标系绘制度分布图
    plt.figure(figsize=(10, 6))
    # 将timestamp转换为Pandas datetime类型
    # 注意，我们需要设定时间戳列为index，才能使用resample
    df.set_index('timestamp', inplace=True)

    # 计算每个箱（每天）的平均度数
    average_degree_per_bin = df.resample('1D').mean()['degree']
    # 可视化每个时间箱中的平均度数
    plt.bar(average_degree_per_bin.index, 
            average_degree_per_bin.values, color='#000080')


    # plt.plot(node_times, degrees, 'bo-', linewidth=2, markersize=8)
    # 添加图表标题和轴标签
    plt.title('Average Degree per Day')
    plt.xlabel('Date')
    plt.ylabel('Average Degree')
    # 优化x轴日期标签显示
    plt.gcf().autofmt_xdate()
    plt.grid(True, which="both", ls="--")
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    plt.savefig(os.path.join(save_dir,f"{graph_name}_t_k.pdf"))
    plt.clf()



