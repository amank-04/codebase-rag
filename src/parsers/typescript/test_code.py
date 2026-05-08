typescript_test_code: str = """
import { Injectable, inject } from '@angular/core';
import type { User } from './types';

const API_URL = process.env.API_URL ?? 'http://localhost:3000';

interface AuthResponse<T> {
  success: boolean;
  data: T;
}

type LoginPayload = {
  email: string;
  password: string;
};

enum UserRole {
  ADMIN = 'admin',
  USER = 'user',
}

function logExecution(
  target: any,
  propertyKey: string,
  descriptor: PropertyDescriptor
) {
  return descriptor;
}

@Injectable()
export class AuthService<T extends User> {
  #privateField = true;

  private cache: Map<string, T> = new Map();

  currentUser: T | null = null;

  constructor() {}

  get isLoggedIn(): boolean {
    return !!this.currentUser;
  }

  set user(user: T | null) {
    this.currentUser = user;
  }

  @logExecution
  async login(payload: LoginPayload): Promise<AuthResponse<T>> {
    try {
      const response = await fetch(`${API_URL}/login`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(payload),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.message ?? 'Login failed');
      }

      this.currentUser = data.user;

      return {
        success: true,
        data: data.user,
      };
    } catch (error) {
      console.error(error);

      return {
        success: false,
        data: null as T,
      };
    }
  }

  logout = (): void => {
    this.currentUser = null;
  };

  findUserById(id: string): T | undefined {
    return this.cache.get(id);
  }

  *userGenerator() {
    for (const [key, value] of this.cache.entries()) {
      yield { key, value };
    }
  }

  static createGuestUser(): User {
    return {
      id: crypto.randomUUID(),
      name: 'Guest',
      role: UserRole.USER,
    };
  }
}

const users: User[] = [
  {
    id: '1',
    name: 'John',
    role: UserRole.ADMIN,
  },
];

const groupedUsers = users.reduce<Record<string, User[]>>(
  (acc, user) => {
    const key = user.role;

    if (!acc[key]) {
      acc[key] = [];
    }

    acc[key].push(user);

    return acc;
  },
  {}
);

const optionalName = users?.[0]?.name ?? 'Unknown';

const dynamicObject = {
  ['computed_' + Date.now()]: true,
};

const regex = /^[A-Z0-9._%+-]+@[A-Z0-9.-]+\\.[A-Z]{2,}$/i;

const promiseExample = Promise.all([
  fetch('/users'),
  fetch('/products'),
]);

switch (users[0]?.role) {
  case UserRole.ADMIN:
    console.log('Admin');
    break;

  default:
    console.log('User');
}

for (const user of users) {
  console.log(user.name);
}

while (false) {
  break;
}

do {
  console.log('run once');
} while (false);

try {
  throw new Error('Example');
} catch (err) {
  console.error(err);
} finally {
  console.log('cleanup');
}

export default AuthService;
"""
