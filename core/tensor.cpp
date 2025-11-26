#include <vector>
#include <iostream>
#include <stdexcept>
#include <format>
#include <string>
#include <algorithm>

class Tensor
{
    private:
        std::vector<double> storage {};
        std::vector<int> shape {};
        std::vector<int> strides {};

        void generateStrides()
        {
            strides.push_back(1);
            for (int i = shape.size() - 1; i > 0; i--)
            {
                strides.push_back(shape[i] * strides.back());
            }

            std::reverse(strides.begin(), strides.end());
        }

        int numel(std::vector<int> input_shape)
        {
            int elements_by_shape = 1;
            for (int i = 0; i < input_shape.size(); i++)
            {
                elements_by_shape *= input_shape[i];
            }
            return elements_by_shape;
        }

    public:
        Tensor(std::vector<double> input_storage, std::vector<int> input_shape)
        {   
            
            if (input_storage.size() != numel(input_shape))
            {
                throw std::invalid_argument("Size of the storage must be equal to the multiplied components of the shape.");
            }

            storage = input_storage;
            shape = input_shape;
            generateStrides();
        }

        double getElement(std::vector<int> position)
        {
            if (position.size() != shape.size())
            {
                throw std::invalid_argument("Invalid number of indexes.");
            }

            int offset = 0;
            for (int i = 0; i < position.size(); i++)
            {
                if (position[i] >= shape[i])
                {
                    std::string exception_text = std::format("Index {} is out of range for dimension {} (size = {})", position[i], i, shape[i]);
                    throw std::invalid_argument(exception_text);
                }
                else if (position[i] < 0)
                {
                    std::string exception_text = std::format("Index {} is negative for dimension {} (size = {})", position[i], i, shape[i]);
                    throw std::invalid_argument(exception_text);
                }

                offset += position[i] * strides[i];
            }

            return storage[offset];
        }

        void setElement(std::vector<int> position, double value)
        {
            if (position.size() != shape.size())
            {
                throw std::invalid_argument("Invalid number of indexes.");
            }

            int offset = 0;
            for (int i = 0; i < position.size(); i++)
            {
                if (position[i] >= shape[i])
                {
                    std::string exception_text = std::format("Index {} is out of range for dimension {} (size = {})", position[i], i, shape[i]);
                    throw std::invalid_argument(exception_text);
                }
                else if (position[i] < 0)
                {
                    std::string exception_text = std::format("Index {} is negative for dimension {} (size = {})", position[i], i, shape[i]);
                    throw std::invalid_argument(exception_text);
                }

                offset += position[i] * strides[i];
            }

            storage[offset] = value;
        }

        void reshape(std::vector<int> new_shape)
        {
            if (numel(new_shape) == storage.size())
            {
                shape = new_shape;
                generateStrides();
            }
            else
            {
                throw std::invalid_argument("Invalid shape: the number of elements implied by the shape does not match the size of the storage.");
            }
        }

        int numel()
        {
            int elements_by_shape = 1;
            for (int i = 0; i < shape.size(); i++)
            {
                elements_by_shape *= shape[i];
            }
            return elements_by_shape;
        }

        int ndim()
        {
            return shape.size();
        }

        int size_dim(int n)
        {
            return shape[n];
        }

        void printInfo()
        {
            for (int index : storage)
            {
                std::cout << index << ' ';
            }
            std::cout << '\n';

            for (int index : shape)
            {
                std::cout << index << ' ';
            }
            std::cout << '\n';

            for (int index : strides)
            {
                std::cout << index << ' ';
            }
            std::cout << '\n';
        }
};

int main()
{
    Tensor tensor = Tensor(std::vector<double>{23.3, 32.3, 11., 321.3, 213.123, 2131.2}, std::vector<int>{2, 3});
    tensor.printInfo();
    std::cout << tensor.size_dim(2) << '\n';
    return 0;
}