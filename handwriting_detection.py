import mnist_loader
import network
import network2

training_data, validation_data, test_data = mnist_loader.load_data_wrapper()

##net = network.Network([784, 30, 10])
net = network2.Network([784, 30, 10])

net.SGD(training_data, 30, 10, 10, lmbda=1000, evaluation_data=validation_data,
        monitor_evaluation_accuracy = True)

##net.SGD(training_data, 30, 10, 3.0, test_data=test_data)
