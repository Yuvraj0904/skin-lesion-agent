import mongoose from 'mongoose';

const MONGOOSE_STATES = Object.freeze({
  0: 'disconnected',
  1: 'connected',
  2: 'connecting',
  3: 'disconnecting',
});

export function getDatabaseStatus() {
  const readyState = mongoose.connection.readyState;
  return {
    readyState,
    status: MONGOOSE_STATES[readyState] || 'unknown',
    connected: readyState === 1,
  };
}

export async function connectDatabase(mongodbUri, logger) {
  mongoose.set('strictQuery', true);

  mongoose.connection.on('error', (error) => {
    logger.error('MongoDB connection error', { error });
  });

  mongoose.connection.on('disconnected', () => {
    logger.warn('MongoDB disconnected');
  });

  await mongoose.connect(mongodbUri, {
    serverSelectionTimeoutMS: 5000,
    socketTimeoutMS: 45000,
    maxPoolSize: 20,
  });

  logger.info('MongoDB connected successfully', {
    host: mongoose.connection.host,
    database: mongoose.connection.name,
  });
}

export async function disconnectDatabase(logger) {
  if (mongoose.connection.readyState !== 0) {
    await mongoose.disconnect();
    logger?.info('MongoDB connection closed');
  }
}
