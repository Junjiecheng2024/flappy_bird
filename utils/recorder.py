"""
Flappy Bird RL Project - GIF Recorder Module

用于录制训练过程的GIF动画
"""

import os
import numpy as np
from typing import Optional, List
from collections import deque

# 尝试导入pygame用于屏幕录制
try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False
    print("Warning: pygame not available, GIF recording disabled")


class GIFRecorder:
    """
    训练过程GIF录制器
    
    用于捕获和保存训练过程动画
    """
    
    def __init__(
        self,
        env,
        agent,
        save_path: str = "training.gif",
        fps: int = 30,
        duration: int = 10  # GIF持续时间（秒）
    ):
        """
        Args:
            env: gymnasium环境
            agent: 训练好的智能体
            save_path: 保存路径
            fps: 帧率
            duration: GIF持续时间（秒）
        """
        if not PYGAME_AVAILABLE:
            raise RuntimeError("pygame is required for GIF recording")
        
        self.env = env
        self.agent = agent
        self.save_path = save_path
        self.fps = fps
        self.duration = duration
        self.max_frames = fps * duration
        
        # 帧存储
        self.frames = []
        
        # 用于环境渲染的surface
        pygame.init()
        screen = pygame.display.set_mode((288, 512))  # Flappy Bird分辨率
        pygame.display.set_caption("Flappy Bird RL Training")
        self.screen = screen
    
    def record_episode(self) -> None:
        """录制一个episode"""
        state, _ = self.env.reset()
        done = False
        frame_count = 0
        
        while not done and frame_count < self.max_frames:
            # 获取动作
            action = self.agent.select_action(state, epsilon=0.0)
            
            # 执行动作
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated
            
            # 渲染并捕获帧
            self.env.render()
            pygame.display.flip()
            
            # 保存屏幕截图作为帧
            frame = pygame.surfarray.array3d(self.screen)
            frame = np.transpose(frame, (1, 0, 2))  # 转换维度
            self.frames.append(frame)
            
            state = next_state
            frame_count += 1
    
    def save_gif(self) -> None:
        """将录制的帧保存为GIF"""
        if not self.frames:
            print("No frames to save")
            return
        
        # 确保目录存在
        os.makedirs(os.path.dirname(self.save_path) or '.', exist_ok=True)
        
        # 使用PIL保存GIF
        try:
            from PIL import Image
            
            images = []
            for frame in self.frames:
                # 转换为PIL Image
                img = Image.fromarray(frame)
                images.append(img)
            
            # 保存
            images[0].save(
                self.save_path,
                save_all=True,
                append_images=images[1:],
                duration=int(1000 / self.fps),  # 每帧持续时间（毫秒）
                loop=0  # 无限循环
            )
            
            print(f"GIF saved to: {self.save_path}")
            
        except ImportError:
            print("PIL not available, cannot save GIF")
    
    def close(self) -> None:
        """关闭pygame"""
        pygame.quit()


class NoGraphicsRecorder:
    """
    无图形界面的录制器
    
    适用于无显示环境的服务器
    使用环境状态的简单可视化
    """
    
    def __init__(self, agent, save_path: str = "training.gif"):
        self.agent = agent
        self.save_path = save_path
        self.frames = []
    
    def generate_summary_gif(
        self,
        env,
        episode_rewards: List[float],
        eval_interval: int = 50,
        num_eval_episodes: int = 5
    ) -> None:
        """
        生成训练摘要GIF
        
        在关键时间点评估并记录
        """
        print("Generating summary GIF...")
        
        for i, reward in enumerate(episode_rewards):
            if i % eval_interval != 0:
                continue
            
            # 简单渲染 - 用文字表示分数
            frame = self._create_text_frame(f"Episode {i}: {reward:.1f}")
            self.frames.append(frame)
        
        self._save_gif()
    
    def _create_text_frame(self, text: str) -> np.ndarray:
        """创建包含文字的简单帧"""
        # 创建一个简单的彩色图像
        height, width = 200, 400
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :] = [50, 50, 50]  # 灰色背景
        return frame
    
    def _save_gif(self) -> None:
        """保存GIF"""
        if not self.frames:
            print("No frames to save")
            return
        
        try:
            from PIL import Image
            
            os.makedirs(os.path.dirname(self.save_path) or '.', exist_ok=True)
            
            images = [Image.fromarray(frame) for frame in self.frames]
            images[0].save(
                self.save_path,
                save_all=True,
                append_images=images[1:],
                duration=500,
                loop=0
            )
            
            print(f"Summary GIF saved to: {self.save_path}")
            
        except ImportError:
            print("PIL not available, cannot save GIF")


def record_trained_agent(
    agent,
    env_id: str = "FlappyBird-v0",
    save_path: str = "results/trained_agent.gif",
    num_episodes: int = 1
) -> None:
    """
    录制训练好的智能体
    
    Args:
        agent: 训练好的智能体
        env_id: 环境ID
        save_path: GIF保存路径
        num_episodes: 录制的episode数
    """
    if PYGAME_AVAILABLE:
        import gymnasium as gym
        from flappy_bird_gymnasium import flappybird
        
        env = gym.make(env_id, render_mode="rgb_array")
        recorder = GIFRecorder(env, agent, save_path=save_path)
        
        try:
            for _ in range(num_episodes):
                recorder.record_episode()
            recorder.save_gif()
        finally:
            recorder.close()
            env.close()
    else:
        print("Cannot record - pygame not available")