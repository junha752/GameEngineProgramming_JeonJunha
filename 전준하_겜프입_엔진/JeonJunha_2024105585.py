import pygame
import numpy as np

class RigidBody:
    def __init__(self, x, y, width, height, mass, elasticity, color):
        visual_height = max(1, int(height))
        self.rect = pygame.Rect(x, y, width, visual_height)
        self.position = np.array([float(x), float(y)])
        self.mass = mass
        self.inv_mass = 1.0 / mass if mass != float('inf') else 0.0
        self.elasticity = elasticity
        self.velocity = np.array([0.0, 0.0])
        self.acceleration = np.array([0.0, 0.0])
        self.color = color
        self.height = height
        self.is_grounded = False

    def apply_force(self, force):
        if self.is_grounded:
            return
        self.acceleration += force / self.mass

    def update(self, dt):
        if self.is_grounded:
            self.velocity = np.array([0.0, 0.0])
            self.acceleration = np.array([0.0, 0.0])
            self.rect.x = int(self.position[0])
            self.rect.y = int(self.position[1])
            return

        self.velocity += self.acceleration * dt
        self.position += self.velocity * dt
        self.rect.x = int(self.position[0])
        self.rect.y = int(self.position[1])
        self.acceleration = np.array([0.0, 0.0])


def check_collision(body1, body2):
    return body1.rect.colliderect(body2.rect)


def resolve_aabb_collision(body1, body2, G_dir, ground_a, VELOCITY_THRESHOLD=20.0):
    rect1, rect2 = body1.rect, body2.rect
    dx = (body2.position[0] + rect2.width / 2) - (body1.position[0] + rect1.width / 2)
    dy = (body2.position[1] + rect2.height / 2) - (body1.position[1] + rect1.height / 2)
    min_dist_x = (rect1.width / 2) + (rect2.width / 2)
    min_dist_y = (rect1.height / 2) + (rect2.height / 2)
    overlap_x = min_dist_x - abs(dx)
    overlap_y = min_dist_y - abs(dy)

    if overlap_x <= 0 or overlap_y <= 0:
        return

    if overlap_x < overlap_y:
        n = np.array([1.0, 0.0]) if dx < 0 else np.array([-1.0, 0.0])
        overlap = overlap_x
    else:
        n = np.array([0.0, 1.0]) if dy < 0 else np.array([0.0, -1.0])
        overlap = overlap_y

    if abs(n[1]) > 0 and body2.mass == float('inf'):
        if (body1.velocity[1] * G_dir) < 0 and (n[1] * G_dir) < 0:
            return

    total_inv_mass = body1.inv_mass + body2.inv_mass
    if total_inv_mass == 0:
        return

    if abs(n[1]) > 0 and body2.mass == float('inf'):
        if abs(body1.velocity[1]) < VELOCITY_THRESHOLD:
            final_y = ground_a.position[1] - body1.rect.height
            body1.position[1] = final_y
            body1.velocity = np.array([0.0, 0.0])
            body1.acceleration = np.array([0.0, 0.0])
            body1.is_grounded = True
            body1.rect.y = int(body1.position[1])
            return

    correction = n * (overlap / total_inv_mass)
    body1.position -= correction * body1.inv_mass
    body2.position += correction * body2.inv_mass

    v_rel = body2.velocity - body1.velocity
    v_dot_n = np.dot(v_rel, n)

    if v_dot_n > 0:
        body1.rect.x = int(body1.position[0])
        body1.rect.y = int(body1.position[1])
        body2.rect.x = int(body2.position[0])
        body2.rect.y = int(body2.position[1])
        return

    elasticity_combined = min(body1.elasticity, body2.elasticity)
    p = -(1.0 + elasticity_combined) * v_dot_n / total_inv_mass
    J = p * n
    body1.velocity -= J * body1.inv_mass

    body1.rect.x = int(body1.position[0])
    body1.rect.y = int(body1.position[1])
    body2.rect.x = int(body2.position[0])
    body2.rect.y = int(body2.position[1])


pygame.init()
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 600
screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
pygame.display.set_caption("Simulation")
clock = pygame.time.Clock()

G = np.array([0.0, 980.0])
G_dir = G[1]
TARGET_FPS = 30

BODY_SIZE = 30
NUM_GROUND_LAYERS = 5
GROUND_HEIGHT = 5
GAP = 40

bodies = []
player = RigidBody(385, 50, BODY_SIZE, BODY_SIZE, 5.0, 0.9, (255, 0, 0))
bodies.append(player)

for i in range(NUM_GROUND_LAYERS):
    y_pos = SCREEN_HEIGHT - (GROUND_HEIGHT + GAP) * (i + 1)
    ground = RigidBody(0, y_pos, SCREEN_WIDTH, GROUND_HEIGHT, float('inf'), 0.5, (100, 100, 100))
    bodies.append(ground)

ground_a = bodies[1]
running = True

while running:
    dt = clock.tick(TARGET_FPS) / 1000.0

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    for body in bodies:
        if body.mass == float('inf'):
            body.rect.x = int(body.position[0])
            body.rect.y = int(body.position[1])
            continue

        if body.is_grounded:
            body.velocity = np.array([0.0, 0.0])
            body.acceleration = np.array([0.0, 0.0])
            body.rect.x = int(body.position[0])
            body.rect.y = int(body.position[1])
            continue

        body.apply_force(G * body.mass)
        body.update(dt)

        if body.rect.left < 0 or body.rect.right > SCREEN_WIDTH:
            body.velocity[0] *= -1 * body.elasticity
            body.position[0] = max(0, min(body.position[0], SCREEN_WIDTH - body.rect.width))
            body.rect.x = int(body.position[0])

        if body.rect.top < 0:
            body.velocity[1] *= -1 * body.elasticity
            body.position[1] = 0
            body.rect.y = int(body.position[1])

    body1 = bodies[0]

    if not body1.is_grounded:
        for i in range(1, len(bodies)):
            body2 = bodies[i]
            if check_collision(body1, body2):
                resolve_aabb_collision(body1, body2, G_dir, ground_a)
                if body1.is_grounded:
                    break

    screen.fill((255, 255, 255))
    for body in bodies:
        pygame.draw.rect(screen, body.color, body.rect)

    pygame.display.flip()

pygame.quit()
