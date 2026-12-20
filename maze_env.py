import numpy as np
import pygame


class MazeEnv:
    """
    Pure 2D Maze environment (no AI or reward logic).
    Actions: 0 = Up, 1 = Down, 2 = Left, 3 = Right
    """

    ACTION_DELTAS = {
        0: (-1, 0),  # Up
        1: (1, 0),   # Down
        2: (0, -1),  # Left
        3: (0, 1),   # Right
    }

    # 1 = Wall, 0 = Open path
    DEFAULT_GRID = [
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        [1, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        [1, 1, 1, 0, 1, 0, 1, 1, 0, 1],
        [1, 0, 0, 0, 0, 0, 1, 0, 0, 1],
        [1, 0, 1, 1, 1, 0, 1, 1, 1, 1],
        [1, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        [1, 1, 1, 0, 1, 1, 1, 1, 0, 1],
        [1, 0, 0, 0, 0, 0, 0, 1, 0, 1],
        [1, 0, 1, 1, 1, 1, 0, 0, 0, 1],
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    ]

    def __init__(self, max_steps=100, cell_size=56):
        self.grid = np.array(self.DEFAULT_GRID, dtype=np.int32)
        self.rows, self.cols = self.grid.shape
        self.start_pos = (1, 1)
        self.goal_pos = (8, 8)
        self.max_steps = max_steps
        self.num_actions = 4

        # Pygame rendering state (initialized lazily on first render)
        self.cell_size = cell_size
        self.hud_height = 48
        self.screen = None
        self.clock = None
        self.font = None

        # Episode state
        self.player_pos = self.start_pos
        self.steps = 0
        self.visited = set()
        self.done = False
        self.reset()

    def reset(self):
        self.player_pos = self.start_pos
        self.steps = 0
        self.visited = {self.start_pos}
        self.done = False
        return self._get_obs()

    def step(self, action):
        if self.done:
            raise RuntimeError("Episode is done. Call reset() before step().")
        if action not in self.ACTION_DELTAS:
            raise ValueError(f"Invalid action {action}. Expected 0, 1, 2, or 3.")

        dr, dc = self.ACTION_DELTAS[action]
        r, c = self.player_pos
        nr, nc = r + dr, c + dc

        hit_wall = False
        if self.grid[nr, nc] == 1:
            hit_wall = True
            nr, nc = r, c  # Stay in place

        self.player_pos = (nr, nc)
        self.steps += 1

        visited_before = (not hit_wall) and (self.player_pos in self.visited)
        self.visited.add(self.player_pos)

        reached_goal = self.player_pos == self.goal_pos
        out_of_steps = (not reached_goal) and (self.steps >= self.max_steps)
        self.done = reached_goal or out_of_steps

        info = {
            "hit_wall": hit_wall,
            "reached_goal": reached_goal,
            "visited_before": visited_before,
            "out_of_steps": out_of_steps,
            "steps": self.steps,
        }
        return self._get_obs(), self.done, info

    def _get_obs(self):
        r, c = self.player_pos
        walls_around = [
            int(self.grid[r - 1, c]),  # Up
            int(self.grid[r + 1, c]),  # Down
            int(self.grid[r, c - 1]),  # Left
            int(self.grid[r, c + 1]),  # Right
        ]
        return {
            "player_pos": self.player_pos,
            "goal_pos": self.goal_pos,
            "grid_size": (self.rows, self.cols),
            "walls_around": walls_around,
            "grid": self.grid.copy(),
        }

    def _init_pygame(self):
        if self.screen is None:
            pygame.init()
            width = self.cols * self.cell_size
            height = self.rows * self.cell_size + self.hud_height
            self.screen = pygame.display.set_mode((width, height))
            pygame.display.set_caption("2D Maze Environment")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("consolas", 18) or pygame.font.SysFont(None, 20)

    def _draw(self, hud_text=""):
        self._init_pygame()

        bg_color = (24, 26, 32)
        wall_color = (58, 65, 82)
        path_color = (232, 236, 244)
        visited_color = (202, 224, 248)
        start_color = (168, 224, 184)
        goal_color = (46, 204, 113)
        player_color = (52, 120, 246)
        grid_line = (190, 196, 208)

        self.screen.fill(bg_color)
        cs = self.cell_size

        for r in range(self.rows):
            for c in range(self.cols):
                rect = pygame.Rect(c * cs, r * cs, cs, cs)
                if self.grid[r, c] == 1:
                    pygame.draw.rect(self.screen, wall_color, rect)
                else:
                    color = visited_color if (r, c) in self.visited else path_color
                    if (r, c) == self.start_pos:
                        color = start_color
                    pygame.draw.rect(self.screen, color, rect)
                    pygame.draw.rect(self.screen, grid_line, rect, 1)

        # Draw goal
        gr, gc = self.goal_pos
        goal_rect = pygame.Rect(gc * cs + 8, gr * cs + 8, cs - 16, cs - 16)
        pygame.draw.rect(self.screen, goal_color, goal_rect, border_radius=8)

        # Draw player
        pr, pc = self.player_pos
        center = (pc * cs + cs // 2, pr * cs + cs // 2)
        pygame.draw.circle(self.screen, player_color, center, cs // 3)

        # Draw HUD bar
        hud_y = self.rows * cs
        text = hud_text if hud_text else f"Steps: {self.steps}/{self.max_steps}"
        surface = self.font.render(text, True, (235, 240, 245))
        self.screen.blit(surface, (14, hud_y + 14))

    def render(self, fps=15, hud_text=""):
        """Call this during AI training/testing to visualize. Returns False if window closed."""
        self._init_pygame()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return False

        self._draw(hud_text=hud_text)
        pygame.display.flip()
        self.clock.tick(fps)
        return True

    def close(self):
        if self.screen is not None:
            pygame.quit()
            self.screen = None
            self.clock = None
            self.font = None


def play_human():
    """Run this file directly to test the maze yourself with Arrow keys / WASD."""
    env = MazeEnv()
    obs = env.reset()
    status = "Arrow/WASD: Move | R: Reset | ESC: Quit"
    running = True

    while running:
        env._draw(hud_text=f"Steps: {env.steps}/{env.max_steps} | {status}")
        pygame.display.flip()
        env.clock.tick(30)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    obs = env.reset()
                    status = "Reset!"
                elif not env.done:
                    key_to_action = {
                        pygame.K_UP: 0, pygame.K_w: 0,
                        pygame.K_DOWN: 1, pygame.K_s: 1,
                        pygame.K_LEFT: 2, pygame.K_a: 2,
                        pygame.K_RIGHT: 3, pygame.K_d: 3,
                    }
                    if event.key in key_to_action:
                        obs, done, info = env.step(key_to_action[event.key])
                        if info["reached_goal"]:
                            status = f"GOAL REACHED in {info['steps']} steps! Press R."
                        elif info["out_of_steps"]:
                            status = "OUT OF STEPS! Press R."
                        elif info["hit_wall"]:
                            status = "Bonked wall!"
                        else:
                            status = "Moving..."

    env.close()


if __name__ == "__main__":
    play_human()