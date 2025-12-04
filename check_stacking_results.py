import pickle
import os

if os.path.exists('models/stacking_results.pkl'):
    with open('models/stacking_results.pkl', 'rb') as f:
        results = pickle.load(f)

    print('STACKING MODEL PERFORMANCE ANALYSIS')
    print('='*50)
    print()
    print('Final Test Set Performance:')
    print(f'  • Top-1 Accuracy: {results["test_accuracy"]:.4f}')
    print(f'  • Top-3 Accuracy: {results["test_top3"]:.4f}')
    print(f'  • Top-5 Accuracy: {results["test_top5"]:.4f}')
    print(f'  • Macro F1 Score: {results["test_f1_macro"]:.4f}')
    print(f'  • Weighted F1 Score: {results["test_f1_weighted"]:.4f}')
    print()

    # Check for overfitting indicators
    print('OVERFITTING ANALYSIS:')
    print('-' * 30)

    if results['test_accuracy'] > 0.99:
        print('WARNING: Test accuracy > 99% - Possible overfitting or data leakage')
    elif results['test_accuracy'] > 0.95:
        print('CAUTION: Test accuracy > 95% - Check for overfitting')
    elif results['test_accuracy'] > 0.90:
        print('Test accuracy > 90% - Good performance, but monitor for overfitting')
    else:
        print('Reasonable test performance - Low overfitting risk')

    if results['test_f1_macro'] > 0.95:
        print('WARNING: Macro F1 > 95% - Possible overfitting on minority classes')

    print()
    print('RECOMMENDATION:')
    if results['test_accuracy'] > 0.95:
        print('Consider simplifying the model. The dataset may be too easy for stacking.')
    else:
        print('Performance looks reasonable for this dataset.')

else:
    print('Stacking results file not found. Please run the stacking notebook first.')