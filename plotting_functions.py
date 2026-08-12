import numpy as np
import matplotlib.pyplot as plt


def plot_loss_comparison(basic_loss_path, checkpoint_loss_path, block_size=1000):
    basic_loss = np.load(basic_loss_path)
    checkpoint_loss = np.load(checkpoint_loss_path)

    def binned_mean(values, block_size):
        means, x = [], []
        for i in range(0, len(values), block_size):
            block = values[i:i + block_size]
            means.append(np.mean(block))
            x.append(i + len(block))
        return x, means

    x1, y1 = binned_mean(basic_loss, block_size)
    x2, y2 = binned_mean(checkpoint_loss, block_size)

    fig, ax1 = plt.subplots(figsize=(4, 3.5))

    ax1.plot(x1, y1, color='tab:blue', marker='o', markersize =1.5, linewidth = 2, label='Basic model (single target)')
    ax1.set_xlabel("Training Episode")
    ax1.set_ylabel("Basic model loss", color='tab:blue')
    ax1.tick_params(axis='y', labelcolor='tab:blue')

    ax2 = ax1.twinx()
    ax2.plot(x2, y2, color='tab:orange', marker='s', markersize =1.5, linewidth = 2, label='Checkpoint model')
    ax2.set_ylabel("Checkpoint model loss", color='tab:orange')
    #ax2.tick_params(axis='y', labelcolor='tab:orange')

    # fig.suptitle("Training loss comparison (separate scales)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2,fontsize=6,
        handlelength=2.0,
        handleheight=0.6,
        handletextpad=0.3,
        borderpad=0.2,
        labelspacing=0.15,
        markerscale=0.5, loc='upper right')

    plt.tight_layout()
    plt.show()


plot_loss_comparison('basic_model_loss.npy', 'checkpoint_model_loss.npy', block_size=1000)